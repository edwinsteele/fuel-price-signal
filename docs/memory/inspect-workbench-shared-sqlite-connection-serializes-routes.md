---
name: inspect-workbench-shared-sqlite-connection-serializes-routes
description: Workbench pages share inspect.py's one connection, so a long query serializes them; an API route that writes or needs isolation must open its own connection.
metadata:
  type: project
---

`fuel_signal/inspect.py` `main()` opens one `check_same_thread=False` connection for every
workbench page. SQLite holds that connection's mutex for each step, and an aggregate or
sort does all its work in the first step. So one cold-disk page query on viking (minutes,
right after a fill) queues every other route on that connection, and a write's transaction
on it would interleave with other requests' work.

The `/api/v1` routes therefore use `db.open_request_connection`, one short-lived connection
per request (#435, #439). Do the same for any new API route; keep the shared connection for
workbench pages only.
