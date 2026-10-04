# Importing drift/serving_alerts registers their job handlers with the
# runtime; importing scheduler registers its Celery beat task (R6.1).
from studio_api.monitor import drift as _drift  # noqa: F401
from studio_api.monitor import scheduler as _scheduler  # noqa: F401
from studio_api.monitor import serving_alerts as _serving_alerts  # noqa: F401
