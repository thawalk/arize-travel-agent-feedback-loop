# Trusted, base-owned toolbox image for candidate tool and test execution (plan D5).
# Build: docker build -t feedback-loop-toolbox:v1 harness/toolbox
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
RUN pip install --no-cache-dir --disable-pip-version-check python-dotenv==1.2.2 pytest==9.2.0
USER 65534:65534
WORKDIR /work
