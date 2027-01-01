# Dockerfile: the recipe for Airlock's container image.
#
#   docker build -t airlock .
#
# The same image runs in two places:
#   locally      a normal web server on port 8080
#   on Lambda    the same web server, with the Lambda Web Adapter beside it
#
# Ordered from what rarely changes (Python, libraries) to what changes daily
# (the code), so a code change reuses every slow step above it.

FROM public.ecr.aws/docker/library/python:3.12-slim

# Lambda sends events in its own format, not HTTP. This small program turns
# each one into a normal web request for uvicorn. Lambda starts anything it
# finds in /opt/extensions. Anywhere else nothing starts it, so it does nothing.
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:1.1.0 \
     /lambda-adapter /opt/extensions/lambda-adapter

# Settings for the adapter:
#   PORT                  where uvicorn listens
#   READINESS_CHECK_PATH  what to ask while waiting for the app to start
#   INVOKE_MODE           pass the reply on as it's produced. The default waits
#                         for the whole reply, and streaming silently stops.
ENV AWS_LWA_PORT=8080 \
    AWS_LWA_READINESS_CHECK_PATH=/health \
    AWS_LWA_INVOKE_MODE=response_stream

# Without this the app keeps everything in memory and has NO spending cap. Set
# here so a deploy that forgets it still has the cap.
ENV AIRLOCK_TABLES=airlock

WORKDIR /app

# Libraries first, in their own layer: slow to install, rarely change.
COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Then the app. If data/index.npz is missing, the build stops here. Make it
# with scripts/build_index.py.
COPY airlock/ airlock/
COPY data/seed.json data/index.npz data/

# Compile the code to bytecode now. Lambda's disk is read-only, so otherwise
# Python would redo it on every cold start.
RUN python -m compileall -q airlock

# Run as an ordinary user, not root: a break-in through the app gets less.
USER nobody

# 0.0.0.0 means "accept connections from outside the container". The usual
# 127.0.0.1 would only accept them from inside it.
CMD ["uvicorn", "airlock.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
