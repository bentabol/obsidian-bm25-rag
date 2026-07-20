---
tags: [demo]
---

# Architecture

## Frontend

A single-page app that polls the worker's status endpoint every five
seconds and renders the current task queue.

## Worker

A background worker that pulls tasks off a queue, processes them, and
writes results back to a small SQLite database.
