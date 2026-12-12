"""Synchronization service for copying subscribed Immich albums into the ContentItem library."""

from __future__ import annotations

import logging
import os
from datetime import timedelta, timezone
from typing import Any

from flask import current_app
from sqlalchemy import func

from backend.extensions import db
from backend.models import AppSettings, ContentItem, ImmichAlbum, ImmichAsset
from backend.services.ai_tagger import tagging_queue
from backend.services.image_processing import create_thumbnail
from backend.services.immich_client import (
    ImmichClient,
    ImmichClientError,
    build_local_filename,
    save_image_bytes_as_jpeg,
)
from backend.services.path_helpers import safe_file_path, thumb_path_for
from backend.services.time_helpers import utcnow

logger = logging.getLogger("inkydocker.immich")


def make_album_tag(album_name: str) -> str:
    """Create a normalized tag string for an Immich album (e.g. `immich:Family`)."""
    clean = " ".join((album_name or "").replace(",", " ").split())
    return f"immich:{clean}" if clean else "immich"


def _merge_tag(existing_tags: str | None, tag: str) -> str:
    parts = [t.strip() for t in (existing_tags or "").split(",") if t.strip()]
    if tag.lower() not in {p.lower() for p in parts}:
        parts.append(tag)
    return ", ".join(parts)


def get_immich_settings() -> tuple[str, str, str, int]:
    """Return `(server_url, api_key, download_quality, sync_interval_minutes)` with env fallback."""
    settings = AppSettings.get_singleton()
    url = (settings.immich_url or current_app.config.get("IMMICH_URL") or "").strip()
    api_key = (settings.immich_api_key or current_app.config.get("IMMICH_API_KEY") or "").strip()
    quality = (settings.immich_download_quality or "original").strip().lower()
    interval = (
        settings.immich_sync_interval_minutes
        if settings.immich_sync_interval_minutes is not None
        else 60
    )
    return url, api_key, quality, interval


def get_immich_client(
    server_url: str | None = None, api_key: str | None = None
) -> ImmichClient:
    """Create an ImmichClient using explicit overrides or saved AppSettings / env defaults."""
    saved_url, saved_key, _, _ = get_immich_settings()
    url = (server_url if server_url is not None else saved_url).strip()
    key = (api_key if api_key else saved_key).strip()
    if not url or not key:
        raise ImmichClientError(
            "Immich is not configured. Enter your Immich server IP/URL and API key in Settings."
        )
    return ImmichClient(server_url=url, api_key=key)


def _discard_unused_album_tag(item: ContentItem, tag: str) -> None:
    other = db.session.scalar(
        db.select(ImmichAsset.id).join(ImmichAlbum).where(
            ImmichAsset.content_id == item.id, ImmichAlbum.tag_name == tag
        )
    )
    if other is None:
        item.tags = ", ".join(t for t in item.tag_list if t != tag)


def _delete_content_if_unused(content_id: int) -> None:
    """Delete a ContentItem and its local files if no remaining ImmichAsset references it."""
    still_referenced = db.session.scalars(
        db.select(ImmichAsset).filter_by(content_id=content_id)
    ).first()
    if still_referenced is not None:
        return

    item = db.session.get(ContentItem, content_id)
    if not item:
        return

    media_path = safe_file_path(current_app.config["MEDIA_FOLDER"], item.filename)
    thumb_path = thumb_path_for(current_app.config["THUMBNAIL_FOLDER"], item.filename)
    for path in (media_path, thumb_path):
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError as exc:
                logger.warning("Could not remove %s: %s", path, exc)

    db.session.delete(item)


def sync_immich_album(
    album: ImmichAlbum,
    *,
    client: ImmichClient | None = None,
) -> dict[str, Any]:
    """Sync all image assets from a subscribed Immich album into local ContentItem records."""
    immich = client or get_immich_client()

    try:
        album_data = immich.get_album(album.immich_album_id)
    except ImmichClientError as exc:
        album.last_sync_status = "error"
        album.last_sync_message = str(exc)[:500]
        db.session.commit()
        raise

    return _sync_album_contents(album, immich, album_data)


def _sync_album_contents(
    album: ImmichAlbum, immich: ImmichClient, album_data: dict[str, Any]
) -> dict[str, Any]:
    """Apply one complete album listing, reusing it for the initial subscription."""
    _, _, quality, _ = get_immich_settings()
    album_name = album_data.get("album_name") or album.name or "Untitled Album"
    old_tag = album.tag_name
    album.name = album_name
    album.tag_name = make_album_tag(album_name)
    remote_assets: list[dict[str, Any]] = album_data["assets"]

    media_folder = current_app.config["MEDIA_FOLDER"]
    thumb_folder = current_app.config["THUMBNAIL_FOLDER"]
    os.makedirs(media_folder, exist_ok=True)
    settings = AppSettings.get_singleton()
    auto_tag = bool(current_app.config.get("AUTO_TAG_ON_UPLOAD", True)) and bool(settings.ai_enabled)

    imported = 0
    skipped = 0
    errors: list[str] = []
    newly_created_ids: list[int] = []

    for asset in remote_assets:
        asset_id = asset["id"]
        orig_name = asset.get("original_filename") or f"{asset_id}.jpg"

        existing_link = db.session.scalars(
            db.select(ImmichAsset).filter_by(immich_asset_id=asset_id, album_id=album.id)
        ).first()
        if existing_link and existing_link.content:
            existing_path = safe_file_path(media_folder, existing_link.content.filename)
            if existing_path and os.path.exists(existing_path):
                existing_link.content.tags = _merge_tag(existing_link.content.tags, album.tag_name)
                skipped += 1
                continue

        # Reuse an already-imported ContentItem if this Immich asset belongs to another subscribed album
        shared_link = db.session.scalars(
            db.select(ImmichAsset).filter_by(immich_asset_id=asset_id)
        ).first()
        content_item: ContentItem | None = None
        if shared_link and shared_link.content:
            shared_path = safe_file_path(media_folder, shared_link.content.filename)
            if shared_path and os.path.exists(shared_path):
                content_item = shared_link.content
                content_item.tags = _merge_tag(content_item.tags, album.tag_name)

        if content_item is None:
            filename = build_local_filename(asset_id, orig_name)
            dest_path = safe_file_path(media_folder, filename)
            if not dest_path:
                errors.append(f"Unsafe filename for {orig_name}")
                continue

            try:
                raw_bytes, _ = immich.download_asset_bytes(asset_id, quality=quality)
                width, height = save_image_bytes_as_jpeg(raw_bytes, dest_path)
                create_thumbnail(dest_path, thumb_path_for(thumb_folder, filename))
            except ImmichClientError as exc:
                logger.error("Failed downloading Immich asset %s: %s", asset_id, exc)
                errors.append(f"{orig_name}: {exc}")
                continue
            except Exception as exc:
                logger.error("Failed processing Immich asset %s: %s", asset_id, exc)
                errors.append(f"{orig_name}: {exc}")
                continue

            title = os.path.splitext(orig_name)[0].replace("_", " ").replace("-", " ").strip() or filename
            existing_by_fname = db.session.scalars(
                db.select(ContentItem).filter_by(filename=filename)
            ).first()
            if existing_by_fname:
                content_item = existing_by_fname
                content_item.width = width
                content_item.height = height
                content_item.file_size = os.path.getsize(dest_path)
                content_item.tags = _merge_tag(content_item.tags, album.tag_name)
            else:
                content_item = ContentItem(
                    kind="photo",
                    title=title[:250],
                    filename=filename,
                    tags=album.tag_name,
                    width=width,
                    height=height,
                    file_size=os.path.getsize(dest_path),
                )
                db.session.add(content_item)
                db.session.flush()
                newly_created_ids.append(content_item.id)

        if existing_link:
            existing_link.content_id = content_item.id
            existing_link.original_filename = orig_name
        else:
            db.session.add(
                ImmichAsset(
                    immich_asset_id=asset_id,
                    album_id=album.id,
                    content_id=content_item.id,
                    original_filename=orig_name,
                )
            )
        imported += 1

    # Keep the previous photos until all replacement downloads have succeeded.
    # Local cleanup never changes the source album.
    removed = 0
    remote_ids = {a["id"] for a in remote_assets}
    album_links = db.session.scalars(db.select(ImmichAsset).filter_by(album_id=album.id)).all()
    for link in album_links:
        detached = not errors and link.immich_asset_id not in remote_ids
        if not detached and album.tag_name == old_tag:
            continue
        item = link.content
        if detached:
            db.session.delete(link)
            db.session.flush()
            removed += 1
        if item:
            _discard_unused_album_tag(item, old_tag)
            if not detached:
                item.tags = _merge_tag(item.tags, album.tag_name)
            if detached and album.remove_deleted:
                _delete_content_if_unused(item.id)

    db.session.flush()
    album.asset_count = (
        db.session.scalar(
            db.select(func.count()).select_from(ImmichAsset).filter_by(album_id=album.id)
        )
        or 0
    )
    album.last_synced_at = utcnow()
    album.last_sync_status = "success" if not errors else "warning"
    album.last_sync_message = (
        f"Synced {imported} new, {skipped} existing"
        + (f", {removed} removed" if removed else "")
        + (f", {len(errors)} error(s)" if errors else "")
    )
    db.session.commit()

    if auto_tag:
        for cid in newly_created_ids:
            tagging_queue.enqueue(cid)

    return {
        "subscription": album.to_dict(),
        "imported": imported,
        "skipped": skipped,
        "removed": removed,
        "errors": errors,
    }


def subscribe_and_sync_album(
    immich_album_id: str,
    *,
    remove_deleted: bool = False,
    sync_now: bool = True,
    client: ImmichClient | None = None,
) -> dict[str, Any]:
    """Subscribe to an Immich album (creating or re-enabling it) and optionally sync immediately."""
    immich = client or get_immich_client()
    album = db.session.scalars(
        db.select(ImmichAlbum).filter_by(immich_album_id=immich_album_id)
    ).first()

    if not album:
        meta = immich.get_album(immich_album_id)
        name = meta.get("album_name") or "Untitled Album"
        album = ImmichAlbum(
            immich_album_id=immich_album_id,
            name=name,
            tag_name=make_album_tag(name),
            enabled=True,
            remove_deleted=bool(remove_deleted),
        )
        db.session.add(album)
        db.session.commit()
        if sync_now:
            return _sync_album_contents(album, immich, meta)
    else:
        album.enabled = True
        album.remove_deleted = bool(remove_deleted)
        db.session.commit()

    if sync_now:
        return sync_immich_album(album, client=immich)

    return {
        "subscription": album.to_dict(),
        "imported": 0,
        "skipped": 0,
        "removed": 0,
        "errors": [],
    }


def unsubscribe_album(album: ImmichAlbum, *, delete_photos: bool = False) -> None:
    """Unsubscribe from an Immich album, optionally removing photos exclusive to it."""
    links = db.session.scalars(db.select(ImmichAsset).filter_by(album_id=album.id)).all()
    items = [link.content for link in links if link.content]
    old_tag = album.tag_name
    db.session.delete(album)
    db.session.flush()
    for item in items:
        _discard_unused_album_tag(item, old_tag)
        if delete_photos:
            _delete_content_if_unused(item.id)
    db.session.commit()


def sync_due_immich_albums(app) -> int:
    """Background scheduler job: sync enabled Immich albums whose sync interval has elapsed."""
    synced = 0
    with app.app_context():
        url, api_key, _, interval = get_immich_settings()
        if not url or not api_key or interval <= 0:
            return 0

        albums = db.session.scalars(db.select(ImmichAlbum).filter_by(enabled=True)).all()
        if not albums:
            return 0

        now = utcnow()
        cutoff = now - timedelta(minutes=interval)
        client = ImmichClient(server_url=url, api_key=api_key)

        for album in albums:
            last_sync = album.last_synced_at
            if last_sync is not None:
                if last_sync.tzinfo is None:
                    last_sync = last_sync.replace(tzinfo=timezone.utc)
                if last_sync > cutoff:
                    continue
            try:
                sync_immich_album(album, client=client)
                synced += 1
            except Exception as exc:
                db.session.rollback()
                logger.error("Auto-sync failed for Immich album %s: %s", album.name, exc)
    return synced
