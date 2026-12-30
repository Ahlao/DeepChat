# ChatPDFs Docker setup

## Windows PowerShell

1. Install Docker Desktop and start it.
2. In this folder, copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```
3. Build and start:
   ```powershell
   docker compose up --build -d
   ```
4. Open http://localhost:8501
5. View logs: `docker compose logs -f app`
6. Stop: `docker compose down`

The `data/pdfs` folder on your host is created by Compose and contains uploaded PDFs and the embedded Qdrant index. Named volumes preserve application logs and downloaded models. Do not use `docker compose down -v` if you want to retain named volumes.

## Notes
- This is a CPU-only setup; first-time embedding model downloads and indexing may take a while. Docker was not available in the generation environment, so the image has not been built or runtime-tested.
- The source uses hardcoded model/provider choices in some paths. Environment keys do not guarantee that every configured provider/model works.
- Streamlit has no application authentication in the supplied code. Do not expose it publicly without adding access controls.
- Embedded Qdrant supports one process accessing its storage; use a standalone Qdrant server for multiple workers or replicas.
