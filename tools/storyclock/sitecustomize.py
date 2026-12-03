"""Make Python's datetime.now() read the test's story date (DOLPHINBENCH_TODAY=YYYY-MM-DD).

The published runs happened before their tests' story dates, so dates in a request were
still ahead. Run later, the agent sees them as past. This shifts datetime by a fixed offset
so "today" is the story date and time still advances. time.time() stays real, so timeouts
and token expiry are unaffected.
"""

import os

_today = os.environ.get("DOLPHINBENCH_TODAY")
if _today:
    import datetime as _dt

    _real = _dt.datetime
    _offset = _dt.datetime.combine(_dt.date.fromisoformat(_today), _real.now().time()) - _real.now()

    class _StoryDatetime(_real):
        @classmethod
        def now(cls, tz=None):
            return _real.now(tz) + _offset

        @classmethod
        def today(cls):
            return _real.today() + _offset

        @classmethod
        def utcnow(cls):
            return _real.utcnow() + _offset

    class _StoryDate(_dt.date):
        @classmethod
        def today(cls):
            return _StoryDatetime.now().date()

    _dt.datetime = _StoryDatetime
    _dt.date = _StoryDate
