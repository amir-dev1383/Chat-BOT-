# Windows / IIS deployment preparation

This example assumes a **dedicated IIS site or subdomain** for the assistant.
Do not put the rewrite rule in the root of the existing Medrik site: it would
forward that site's other pages to the chatbot.

1. Back up SQL Server and copy the project to the Windows server. Install the
   Microsoft ODBC Driver for SQL Server and a compatible Python version.
2. Create `venv`, install `requirements.txt`, and set the server's `.env` with
   the real database connection, a unique `APP_SECRET_KEY`, and `OPENAI_API_KEY`.
   Keep `AI_BILLING_READY=0`. The free online pilot uses 100 calls per user and a
   $10 company budget per UTC month; set `FREE_ONLINE_AI_ENABLED=1` only after
   the quota tables are created.
3. Once, after a database backup, run this from the project folder:

   ```powershell
   venv\Scripts\python.exe -c "from app import init_db; init_db()"
   ```

   This initializes the app and
   the online quota tables. Verify the command completes before enabling traffic.
4. Install IIS URL Rewrite and Application Request Routing, enable ARR proxy,
   and use `web.config.example` as the `web.config` for the **dedicated** IIS
   site. Bind the site to HTTPS and point its certificate at the site.
5. Run `start_waitress.ps1` as a persistent Windows service under a dedicated
   account with read access to the project and database credentials. IIS must
   be the only public entry; port 5001 stays bound to `127.0.0.1`.
6. Test login, an approved FAQ, a general accounting question, an unanswered
   Medrik question, a denied module, the 45-minute timeout, and the monthly
   quota before inviting customers. Confirm IIS preserves the HTTPS scheme and
   session cookies are Secure.

The server account must be able to reach SQL Server and `api.openai.com`.
Hosting, domain, TLS certificate, service registration, backup/restore, and
site login integration require access to the company's Windows environment.
