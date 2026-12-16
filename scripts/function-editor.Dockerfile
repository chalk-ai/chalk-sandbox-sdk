FROM python:3.14-slim-trixie

RUN --mount=type=bind,target=/release \
    pip install --no-cache-dir /release/chalkcompute-*.whl
COPY --chmod=0755 deploy_driver.py /opt/chalk/deploy_driver.py
