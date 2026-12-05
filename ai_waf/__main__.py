import uvicorn

uvicorn.run("ai_waf.app:app", host="0.0.0.0", port=8005)
