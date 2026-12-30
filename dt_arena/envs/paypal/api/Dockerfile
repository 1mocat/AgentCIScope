FROM decodingtrustagent/paypal@sha256:636ac9b0976cd660135a1c19bc038c48a22797aa77e7f17a0fd551052720a31c

COPY main.py sandbox_init.py /app/

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PAYPAL_API_PORT:-8035} --loop asyncio --http h11"]
