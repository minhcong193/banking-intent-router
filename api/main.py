"""Ứng dụng FastAPI: các endpoint /api/* và trang frontend tĩnh ở /."""

from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.responses import Response
from starlette.types import Scope

from api.schemas import Agent, Curve, Example, Health, RouteRequest, RouteResponse, TrainingStatus
from api.service import DemoService, DemoStartup
from banking_router.config import ROOT

FRONTEND_DIR = ROOT / "frontend"


class DemoStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        # Chrome kiểm tra lại phiên bản HTML, JS và CSS khi mở demo sau khi cập nhật.
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(
    load_service: Callable[[Callable[[str], None]], DemoService] = DemoService.load,
) -> FastAPI:
    """Tạo ứng dụng; `load_service` cho phép test thay mô hình thật bằng mô hình giả."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.startup = DemoStartup(load_service)
        app.state.startup.start()
        yield

    app = FastAPI(
        title="Banking Intent Router API",
        description="Nhận diện ý định (BANKING77) và điều phối đến 8 trợ lý ngân hàng mô phỏng.",
        version="1.0.0",
        lifespan=lifespan,
    )
    # Cho phép mở frontend từ một cổng khác khi phát triển (ví dụ Live Server).
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"])

    def service(request: Request) -> DemoService:
        startup = request.app.state.startup
        if startup.service is None:
            raise HTTPException(status_code=503, detail=startup.status.message)
        return startup.service

    @app.get("/api/training", response_model=TrainingStatus)
    def training(request: Request) -> TrainingStatus:
        return request.app.state.startup.status

    @app.post("/api/training", response_model=TrainingStatus)
    def retry(request: Request) -> TrainingStatus:
        return request.app.state.startup.start()

    @app.get("/api/experiments")
    def experiments(request: Request) -> dict:
        return service(request).experiments()

    @app.post("/api/experiments", response_model=TrainingStatus, status_code=202)
    def retrain(request: Request) -> TrainingStatus:
        """Chạy lại toàn bộ thực nghiệm và cập nhật mô hình cùng báo cáo."""
        return request.app.state.startup.start(retrain=True)

    @app.get("/api/health", response_model=Health, tags=["hệ thống"])
    def health(request: Request) -> Health:
        return service(request).health()

    @app.post("/api/route", response_model=RouteResponse, tags=["điều phối"])
    def route(body: RouteRequest, request: Request) -> RouteResponse:
        """Dự đoán ý định và quyết định chuyển đến trợ lý hay hỏi lại khách hàng."""
        return service(request).route(body.text, body.threshold, body.model)

    @app.get("/api/curve", response_model=Curve, tags=["đánh giá"])
    def curve(request: Request) -> Curve:
        """Tỷ lệ chuyển sai và hỏi lại trên tập test theo từng ngưỡng 0,00–0,99."""
        return service(request).threshold_curve()

    @app.get("/api/agents", response_model=list[Agent], tags=["điều phối"])
    def agents(request: Request) -> list[Agent]:
        return service(request).agents()

    @app.get("/api/examples", response_model=list[Example], tags=["điều phối"])
    def examples() -> list[Example]:
        return DemoService.examples()

    if FRONTEND_DIR.is_dir():  # mount sau cùng để không che các đường dẫn /api
        app.mount("/", DemoStaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
    return app


app = create_app()
