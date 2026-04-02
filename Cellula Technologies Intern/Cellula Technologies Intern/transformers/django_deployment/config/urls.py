"""
Django URL Configuration
"""
from django.urls import path, include
from django.http import HttpResponse
from rest_framework.routers import DefaultRouter
from predictor.views import PredictionViewSet, HealthCheckView

router = DefaultRouter()
router.register(r'predictions', PredictionViewSet, basename='prediction')


def home(request):
        html = """
        <!doctype html>
        <html lang="en">
            <head>
                <meta charset="utf-8" />
                <meta name="viewport" content="width=device-width, initial-scale=1" />
                <title>Video Theft Classification API</title>
                <style>
                    body { font-family: Segoe UI, Tahoma, Arial, sans-serif; margin: 2rem; line-height: 1.5; }
                    h1 { margin-bottom: 0.5rem; }
                    ul { padding-left: 1.2rem; }
                    code { background: #f3f4f6; padding: 0.15rem 0.35rem; border-radius: 4px; }
                </style>
            </head>
            <body>
                <h1>Video Theft Classification API</h1>
                <p>The Django server is running successfully.</p>
                <ul>
                    <li>Health check: <a href="/api/health/">/api/health/</a></li>
                    <li>Predictions list: <a href="/api/predictions/">/api/predictions/</a></li>
                    <li>Predict endpoint (GET help): <a href="/api/predictions/predict/">/api/predictions/predict/</a></li>
                </ul>
                <p>Use <code>POST /api/predictions/predict/</code> with an image file for inference.</p>
            </body>
        </html>
        """
        return HttpResponse(html)

urlpatterns = [
        path('', home, name='home'),
    path('api/', include(router.urls)),
    path('api/health/', HealthCheckView.as_view(), name='health-check'),
]
