# AI-First CRM HCP Module

A FastAPI backend for Healthcare Professional (HCP) relationship management with AI-assisted interaction tracking, follow-up automation, and product information search.

## What this project does

- Stores HCP interactions such as meetings, calls, and emails
- Tracks follow-up tasks to ensure next actions are completed
- Stores and searches product information content
- Provides an AI chat endpoint for natural language guidance
- Includes a homepage and interactive API docs

## How to run

1. Open a terminal in this project folder.
2. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
3. Start the app:
   ```bash
   python app.py
   ```
4. Open the app in your browser:
   - Homepage: `http://127.0.0.1:8000/`
   - API docs: `http://127.0.0.1:8000/docs`

## Main endpoints

- `GET /health` - service health check
- `GET /api/interactions` - list all interactions
- `POST /api/interactions` - create a new interaction
- `PUT /api/interactions/{id}` - update an interaction
- `DELETE /api/interactions/{id}` - delete an interaction
- `POST /api/followups` - create a follow-up task
- `GET /api/followups` - list follow-up tasks
- `POST /api/product-info` - add product documentation
- `GET /api/product-info/search?query=...` - search product content
- `POST /api/chat` - AI chat endpoint

## How to upload to GitHub

1. Create a new repository on GitHub.
2. In your local project folder, run:
   ```bash
   git init
   git add .
   git commit -m "Initial project commit"
   git remote add origin https://github.com/<your-username>/<repo-name>.git
   git branch -M main
   git push -u origin main
   ```

## How to deploy publicly

This repo is ready for deployment to services like Railway, Render, or Fly.io.

If you use Railway:
1. Create an account at https://railway.app.
2. Connect your GitHub account.
3. Create a new project from your repository.
4. Railway will detect `requirements.txt`, `runtime.txt`, and `Procfile`.
5. Deploy and open the public URL.

Once deployed, visitors can use:
- `https://<your-app>.railway.app/`
- `https://<your-app>.railway.app/docs`

## What to add to your resume

**AI-First CRM HCP Module**
- Built a FastAPI backend for healthcare CRM with interaction logging, follow-up task tracking, and product search
- Developed a homepage and interactive API interface for easy testing
- Used Python, FastAPI, SQLAlchemy, and SQLite

## Notes

- If you want to enable the AI chat feature, set the `GROQ_API_KEY` environment variable before running the app.
- The project includes an interactive docs interface at `/docs` for entering request parameters and testing endpoints.
