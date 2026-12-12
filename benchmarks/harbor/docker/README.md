# Agent-plugin images for Harbor

Harbor injects the OpenHands agent server into the task container through the
`/agent-server` plugin volume. The upstream image
(`vendor/software-agent-sdk/.../Dockerfile.agent-plugin`) only bundles **glibc**
Python runtimes, so tasks whose image is musl-based (Alpine, e.g. some SWE-bench
Pro V2 Go images) cannot start it.

## Musl plugin

`Dockerfile.agent-plugin-musl` builds a self-contained musl `/agent-server`
volume using uv-managed musl CPython and musllinux wheels. Build it from the
vendored SDK checkout (Docker build context):

```bash
cd vendor/software-agent-sdk
docker build \
  -f ../../benchmarks/harbor/docker/Dockerfile.agent-plugin-musl \
  -t 021harbor.zero2x.org/zj021/openhands-agent-plugin:musl .
docker push 021harbor.zero2x.org/zj021/openhands-agent-plugin:musl
```

The plugin is selected automatically when the task image reports musl libc; pass
it to `harbor-infer` / `harbor-infer-miniswe`:

```bash
uv run harbor-infer .llm_config/lfu-deepseek.json \
  --tasks-path thirdparty/SWE-bench_Pro-os-v2/v2/tasks \
  --allow-shared-verifier-network-mismatch \
  --agent-plugin-image 021harbor.zero2x.org/zj021/openhands-agent-plugin:latest \
  --agent-plugin-image-musl 021harbor.zero2x.org/zj021/openhands-agent-plugin:musl \
  ...
```

The launcher probes the task image with `ldd --version`; on musl it uses the musl
plugin (and raises a clear error if `--agent-plugin-image-musl` is missing).
Because the image is scratch + `VOLUME /agent-server`, the musl interpreter and
its wheels in the volume rely on the task image's own musl loader.

## Verifying an image

```bash
CID=$(docker create 021harbor.zero2x.org/zj021/openhands-agent-plugin:musl true)
docker run --rm --volumes-from "$CID" alpine:3.20 \
  /agent-server/.venv/bin/python -c \
  "import openhands.agent_server; from openhands.sdk.context.condenser import ReplaySummarizingCondenser; print('musl plugin OK')"
docker rm "$CID"
```
