"""Service fixtures. Real model calls and the deployment databases stay out of tests."""
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import server
else:
    import server


class FixtureReview:
    async def review_upload(self, photo):
        return "allow", ""

    async def review_public(self, **kwargs):
        return "allow"


def isolated_app(**kwargs):
    kwargs.setdefault("moderator", FixtureReview())
    kwargs.setdefault("browser_guard", False)
    if all(k in kwargs for k in ("community_db", "feedback_db", "feedback_images")):
        return server.create_app(**kwargs)
    temp = TemporaryDirectory(prefix="shudou-fixture-")
    root = Path(temp.name)
    kwargs.setdefault("community_db", root / "community.db")
    kwargs.setdefault("feedback_db", root / "feedback.db")
    kwargs.setdefault("feedback_images", root / "images")
    kwargs.setdefault("quota_path", root / "quota.db")
    kwargs.setdefault("stats_db", root / "stats.db")
    kwargs.setdefault("h3_lock_path", root / "h3.lock")
    try:
        app = server.create_app(**kwargs)
    except Exception:
        temp.cleanup()
        raise

    async def cleanup(_):
        temp.cleanup()

    app.on_cleanup.append(cleanup)
    return app
