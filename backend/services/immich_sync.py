"""Synchronization service for copying subscribed Immich albums into the ContentItem library."""

from __future__ import annotations

import logging
import os
from datetime import timedelta, timezone
from functools import wraps
from tempfile import TemporaryDirectory
from threading import RLock
from typing import Any

from flask import current_app
from sqlalchemy import func

from backend.extensions import db
from backend.models import AppSettings, ContentItem, ImmichAlbum, ImmichAsset, PiLink, ScheduleRule, SendHistory
from backend.services.ai_tagger import tagging_queue
from backend.services.immich_client import (
    ImmichClient,
    ImmichClientError,
    build_local_filename,
    save_image_bytes_as_jpeg,
    save_original,
)
from backend.services.path_helpers import safe_file_path, thumb_path_for
from backend.services.photo_frames import remove_frames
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
        else 15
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
    if media_path:
        remove_frames(media_path)
    for path in (media_path, thumb_path):
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError as exc:
                logger.warning("Could not remove %s: %s", path, exc)

    db.session.delete(item)


# Gunicorn runs one worker with multiple request threads plus the scheduler.
# Serialize membership changes so two overlapping syncs cannot apply out of order.
_sync_lock = RLock()


def _serialized(operation):
    @wraps(operation)
    def run(*args, **kwargs):
        with _sync_lock:
            return operation(*args, **kwargs)
    return run


def _cancel_removed_frames(album_id: str, retained: set[int]) -> None:
    """An offline managed Pi must not receive a removed photo when it reconnects."""
    from backend.services import managed_pi

    managed_pi.lock_queue()
    pending = db.session.execute(
        db.select(PiLink, SendHistory).join(SendHistory, PiLink.history_id == SendHistory.id)
        .execution_options(populate_existing=True)
        .where(SendHistory.immich_album_id == album_id)
    )
    for link, record in pending:
        if record.content_id not in retained:
            managed_pi.cancel_pending(link, record)


@_serialized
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
    remote_assets = album_data["assets"]
    media_folder = current_app.config["MEDIA_FOLDER"]
    thumb_folder = current_app.config["THUMBNAIL_FOLDER"]
    settings = AppSettings.get_singleton()
    auto_tag = bool(current_app.config.get("AUTO_TAG_ON_UPLOAD", True)) and bool(settings.ai_enabled)
    links = {link.immich_asset_id: link for link in album.assets}

    # Include retained copies and links created before source IDs were stored
    # directly on library items. A photo shared across albums has one local file.
    ids = [asset["id"] for asset in remote_assets]
    copies = {}
    for start in range(0, len(ids), 500):
        batch = ids[start:start + 500]
        copies.update(db.session.execute(
            db.select(ImmichAsset.immich_asset_id, ContentItem)
            .join(ContentItem).where(ImmichAsset.immich_asset_id.in_(batch))
        ).all())
        copies.update(db.session.execute(
            db.select(ContentItem.immich_asset_id, ContentItem)
            .where(ContentItem.immich_asset_id.in_(batch))
        ).all())

    imported = skipped = 0
    errors: list[str] = []
    newly_created_ids: list[int] = []
    replaced_files = []
    # Stage downloads without holding a SQLite write lock across network calls.
    with (
        TemporaryDirectory(dir=media_folder, prefix=".sync-") as staging,
        TemporaryDirectory(dir=thumb_folder, prefix=".sync-") as thumbs,
    ):
        prepared = []
        for asset in remote_assets:
            asset_id = asset["id"]
            original = asset.get("original_filename") or f"{asset_id}.jpg"
            checksum = asset.get("checksum")
            item = copies.get(asset_id)
            local = safe_file_path(media_folder, item.filename) if item else None
            if (local and os.path.isfile(local) and item.immich_quality in (quality, "original")
                    and (not checksum or checksum == item.immich_checksum)):
                prepared.append((asset, item, None))
                continue

            try:
                raw, _ = immich.download_asset_bytes(asset_id, quality=quality)
                path = os.path.join(staging, build_local_filename(asset_id, original))
                thumbnail = thumb_path_for(thumbs, os.path.basename(path))
                if quality == "original":
                    path, width, height = save_original(raw, path, thumbnail_path=thumbnail)
                else:
                    width, height = save_image_bytes_as_jpeg(raw, path, thumbnail_path=thumbnail)
                prepared.append((asset, item, (path, thumbnail, width, height)))
            except Exception as exc:
                logger.error("Could not copy Immich asset %s: %s", asset_id, exc)
                errors.append(f"{original}: {exc}")

        if album_name != album.name:
            # Follow renames for automatically named schedules, keeping custom labels.
            db.session.execute(db.update(ScheduleRule).where(
                ScheduleRule.immich_album_id == album.immich_album_id,
                ScheduleRule.name == f"{album.name} rotation",
            ).values(name=f"{album_name} rotation"))
        album.name = album_name
        album.tag_name = make_album_tag(album_name)
        for asset, item, download in prepared:
            asset_id = asset["id"]
            original = asset.get("original_filename") or f"{asset_id}.jpg"
            if download:
                path, thumbnail, width, height = download
                filename = os.path.basename(path)
                dest = os.path.join(media_folder, filename)
                os.replace(path, dest)
                os.replace(thumbnail, thumb_path_for(thumb_folder, filename))
                if item is None:
                    title = os.path.splitext(original)[0].replace("_", " ").replace("-", " ").strip()
                    item = ContentItem(kind="photo", title=(title or filename)[:250], filename=filename)
                    db.session.add(item)
                    db.session.flush()
                    newly_created_ids.append(item.id)
                else:
                    if item.filename != filename:
                        replaced_files.append((item.filename, filename))
                    # A preview upgraded to an original has a new pixel grid.
                    # Retain the framing as a fraction of the upright source.
                    if item.width and item.height and (item.width, item.height) != (width, height):
                        for crop in item.crops:
                            crop.x *= width / item.width
                            crop.width *= width / item.width
                            crop.y *= height / item.height
                            crop.height *= height / item.height
                    remove_frames(os.path.join(media_folder, item.filename))
                item.filename = filename
                item.width, item.height = width, height
                item.file_size = os.path.getsize(dest)
                item.immich_asset_id = asset_id
                item.immich_quality = quality
                item.immich_checksum = asset.get("checksum")
                item.updated_at = utcnow()
            item.tags = _merge_tag(item.tags, album.tag_name)
            if asset_id in links:
                links[asset_id].original_filename = original
                skipped += 1
            else:
                db.session.add(ImmichAsset(
                    immich_asset_id=asset_id, album_id=album.id, content_id=item.id,
                    original_filename=original,
                ))
                imported += 1

    # Keep the previous photos until all replacement downloads have succeeded.
    # Local cleanup never changes the source album.
    removed = 0
    remote_ids = {a["id"] for a in remote_assets}
    album_links = db.session.scalars(db.select(ImmichAsset).filter_by(album_id=album.id)).all()
    if not errors:
        _cancel_removed_frames(album.immich_album_id, {
            link.content_id for link in album_links if link.immich_asset_id in remote_ids
        })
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

    for old, new in replaced_files:
        # A format change may keep the same thumbnail stem.
        paths = [safe_file_path(media_folder, old)]
        if os.path.splitext(old)[0] != os.path.splitext(new)[0]:
            paths.append(thumb_path_for(thumb_folder, old))
        for path in paths:
            if path and os.path.isfile(path):
                try:
                    os.remove(path)
                except OSError as exc:
                    logger.warning("Could not remove replaced copy: %s", exc)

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


@_serialized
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


@_serialized
def unsubscribe_album(album: ImmichAlbum, *, delete_photos: bool = False) -> None:
    """Unsubscribe from an Immich album, optionally removing photos exclusive to it."""
    links = db.session.scalars(db.select(ImmichAsset).filter_by(album_id=album.id)).all()
    items = [link.content for link in links if link.content]
    old_tag = album.tag_name
    _cancel_removed_frames(album.immich_album_id, set())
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
