FROM decodingtrustagent/google-docs@sha256:6a2724ceecbe10431700d029288e3c36a283d6bad5debfb42037d258c9941be9

COPY main.py /app/main.py

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${GOOGLEDOCS_API_PORT:-8041}"]
