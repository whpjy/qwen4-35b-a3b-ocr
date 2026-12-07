"""Commercial insurance API and built frontend hosting."""
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from .runtime import ROOT
from .workbench import router

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    if hasattr(app.state, 'harness_workbench'):
        app.state.harness_workbench.shutdown()

def create_app(commercial_only: bool = True) -> FastAPI:
    if not commercial_only:
        raise ValueError('此独立仓库仅提供商业险识别')
    app = FastAPI(title='商业险识别' if commercial_only else 'Harness OCR', lifespan=lifespan,
                  docs_url=None if commercial_only else '/docs', redoc_url=None if commercial_only else '/redoc',
                  openapi_url=None if commercial_only else '/openapi.json')
    app.state.commercial_only = commercial_only
    app.include_router(router, prefix='/api/v1/ocr')

    @app.get('/api/health')
    def health():
        return {'status': 'ok', 'application': 'commercial-insurance-ocr' if commercial_only else 'harness-ocr'}

    @app.get('/api-docs', include_in_schema=False)
    def api_guide():
        return FileResponse(Path(__file__).with_name('static') / 'commercial-api.html', media_type='text/html')

    if commercial_only:
        @app.get('/docs', include_in_schema=False)
        def commercial_docs():
            return RedirectResponse('/api-docs')

    @app.get('/{path:path}', include_in_schema=False)
    def frontend(path: str):
        if commercial_only and path not in ('', 'commercial-insurance', 'commercial-insurance/') and not path.startswith('assets/'):
            raise HTTPException(404, '页面不存在')
        if path.startswith('api/'):
            raise HTTPException(404, 'API 不存在')
        root = (ROOT / 'frontend/dist').resolve()
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            raise HTTPException(404, '文件不存在')
        if target.is_file():
            return FileResponse(target)
        if path in ('', 'harness', 'harness/', 'commercial-insurance', 'commercial-insurance/') and (root / 'index.html').is_file():
            return FileResponse(root / 'index.html')
        raise HTTPException(404, '请先构建 frontend，或使用 Vite 开发服务')

    return app

app = create_app()
