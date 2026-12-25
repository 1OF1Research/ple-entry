# agent-embassy-ple

Agent harness entry for the Physical Engineering's
Last Exam competition. A protocol-v1 WebSocket
server (serve.py) with a bounded agent loop and
the four protocol tools; a small model proxy
(model_proxy.py) routes any sponsored model name
to the backend in use, so development runs use a
self-hosted model and the official run uses the
sponsored model named in submission.yaml.

Development runs: uv run python eval/run.py on
this entry from the venue's host kit. Local
development used a self-hosted open-weight model
and, for the program-checked task, a program
checker; the judge-graded local runs are recorded
as unmeasured in the writeup.
