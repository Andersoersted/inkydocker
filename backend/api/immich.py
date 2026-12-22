"""REST API endpoints for Immich connection testing, album browsing, and subscriptions."""

from __future__ import annotations

from flask import Blueprint, Response, jsonify, request

from backend.extensions import db
from backend.models import ContentItem, ImmichAlbum, ImmichAsset
from backend.services.immich_client import ImmichClientError
from backend.services.url_safety import sanitize_image_mime, validate_safe_path_id
from backend.services.immich_sync import (
    get_immich_client,
    subscribe_and_sync_album,
    sync_immich_album,
    unsubscribe_album,
)

immich_bp = Blueprint("api_immich", __name__, url_prefix="/api/v1/immich")


@immich_bp.route("/test", methods=["POST"])
def test_immich():
    data = request.get_json(silent=True) or {}
    server_url = data.get("immich_url")
    api_key = data.get("immich_api_key")

    try:
        client = get_immich_client(
            server_url=str(server_url).strip() if server_url is not None else None,
            api_key=str(api_key).strip() if api_key else None,
        )
        result = client.test_connection()
        return (
            jsonify(
                {
                    "ok": True,
                    "album_count": result["album_count"],
                    "message": f"Connected to Immich ({result['album_count']} albums found)",
                }
            ),
            200,
        )
    except ImmichClientError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@immich_bp.route("/albums", methods=["GET"])
def list_immich_albums():
    try:
        client = get_immich_client()
        remote_albums = client.list_albums()
    except ImmichClientError as exc:
        return jsonify({"error": str(exc)}), 400

    subs_by_remote_id = {
        s.immich_album_id: s for s in db.session.scalars(db.select(ImmichAlbum)).all()
    }
    merged = []
    for album in remote_albums:
        sub = subs_by_remote_id.get(album["id"])
        merged.append(
            {
                **album,
                "subscribed": sub is not None and bool(sub.enabled),
                "subscription": sub.to_dict() if sub else None,
            }
        )

    return jsonify({"albums": merged}), 200


@immich_bp.route("/subscriptions", methods=["GET"])
def list_subscriptions():
    if request.args.get("summary") == "1":
        # The Library only needs a count and one cover. Aggregate in SQLite
        # instead of shipping (and joining) every asset ID in the browser.
        covers = db.select(
            ImmichAsset.album_id,
            db.func.count().label("size"),
            db.func.min(ImmichAsset.content_id).label("cover_id"),
        ).group_by(ImmichAsset.album_id).subquery()
        rows = db.session.execute(
            db.select(ImmichAlbum, covers.c.size, ContentItem)
            .outerjoin(covers, covers.c.album_id == ImmichAlbum.id)
            .outerjoin(ContentItem, ContentItem.id == covers.c.cover_id)
            .order_by(ImmichAlbum.name, ImmichAlbum.id)
        )
        return jsonify(subscriptions=[
            {**album.to_dict(), "asset_count": size or 0,
             "cover_url": cover.to_dict()["thumbnail_url"] if cover else None}
            for album, size, cover in rows
        ])
    # Local membership stays available offline, including empty and same-name
    # albums. Use one query for all links instead of loading each photo.
    subs = db.session.scalars(db.select(ImmichAlbum).order_by(ImmichAlbum.name, ImmichAlbum.id))
    albums = {sub.id: {**sub.to_dict(), "content_ids": []} for sub in subs}
    for album_id, content_id in db.session.execute(
        db.select(ImmichAsset.album_id, ImmichAsset.content_id).order_by(ImmichAsset.content_id)
    ):
        albums[album_id]["content_ids"].append(content_id)
    for album in albums.values():
        album["asset_count"] = len(album["content_ids"])
    return jsonify({"subscriptions": list(albums.values())}), 200


@immich_bp.route("/subscriptions", methods=["POST"])
def create_subscription():
    data = request.get_json(silent=True) or {}
    immich_album_id = str(data.get("immich_album_id") or "").strip()
    if not immich_album_id:
        return jsonify({"error": "immich_album_id is required"}), 400

    remove_deleted = data.get("remove_deleted", False)
    if not isinstance(remove_deleted, bool):
        return jsonify({"error": "remove_deleted must be a boolean"}), 400
    sync_now = bool(data.get("sync_now", True))

    try:
        result = subscribe_and_sync_album(
            immich_album_id,
            remove_deleted=remove_deleted,
            sync_now=sync_now,
        )
        return jsonify(result), 200
    except ImmichClientError as exc:
        return jsonify({"error": str(exc)}), 400


@immich_bp.route("/subscriptions/<int:sub_id>", methods=["PATCH"])
def update_subscription(sub_id: int):
    sub = db.session.get(ImmichAlbum, sub_id)
    if not sub:
        return jsonify({"error": "Subscription not found"}), 404

    data = request.get_json(silent=True) or {}
    if "remove_deleted" in data and not isinstance(data["remove_deleted"], bool):
        return jsonify({"error": "remove_deleted must be a boolean"}), 400
    if "enabled" in data:
        sub.enabled = bool(data["enabled"])
    if "remove_deleted" in data:
        sub.remove_deleted = data["remove_deleted"]
    db.session.commit()
    return jsonify({"subscription": sub.to_dict()}), 200


@immich_bp.route("/subscriptions/<int:sub_id>/sync", methods=["POST"])
def sync_subscription(sub_id: int):
    sub = db.session.get(ImmichAlbum, sub_id)
    if not sub:
        return jsonify({"error": "Subscription not found"}), 404

    try:
        result = sync_immich_album(sub)
        return jsonify(result), 200
    except ImmichClientError as exc:
        return jsonify({"error": str(exc)}), 400


@immich_bp.route("/sync-all", methods=["POST"])
def sync_all_subscriptions():
    subs = db.session.scalars(db.select(ImmichAlbum).filter_by(enabled=True)).all()
    if not subs:
        return jsonify({"synced": 0, "imported": 0, "skipped": 0, "removed": 0, "errors": []}), 200

    try:
        client = get_immich_client()
    except ImmichClientError as exc:
        return jsonify({"error": str(exc)}), 400

    total_imported = 0
    total_skipped = 0
    total_removed = 0
    errors = []
    synced = 0

    for sub in subs:
        try:
            res = sync_immich_album(sub, client=client)
            synced += 1
            total_imported += res["imported"]
            total_skipped += res["skipped"]
            total_removed += res["removed"]
            errors.extend(res["errors"])
        except ImmichClientError as exc:
            errors.append(f"{sub.name}: {exc}")

    return (
        jsonify(
            {
                "synced": synced,
                "imported": total_imported,
                "skipped": total_skipped,
                "removed": total_removed,
                "errors": errors,
            }
        ),
        200,
    )


@immich_bp.route("/subscriptions/<int:sub_id>", methods=["DELETE"])
def delete_subscription(sub_id: int):
    sub = db.session.get(ImmichAlbum, sub_id)
    if not sub:
        return jsonify({"error": "Subscription not found"}), 404

    delete_photos = (request.args.get("delete_photos") or "").lower() == "true"
    unsubscribe_album(sub, delete_photos=delete_photos)
    return jsonify({"deleted": True}), 200


@immich_bp.route("/thumbnail/<asset_id>", methods=["GET"])
def proxy_thumbnail(asset_id: str):
    try:
        asset_id = validate_safe_path_id(asset_id, "asset ID")
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    size = request.args.get("size", "thumbnail")
    if size not in {"thumbnail", "preview"}:
        size = "thumbnail"
    try:
        client = get_immich_client()
        content, content_type = client.get_asset_thumbnail(asset_id, size=size)
    except ImmichClientError as exc:
        status = exc.status_code if exc.status_code in {401, 403, 404} else 502
        return jsonify({"error": str(exc)}), status

    resp = Response(content, mimetype=sanitize_image_mime(content_type, default="image/webp"))
    resp.headers["Cache-Control"] = "private, max-age=300"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    return resp
