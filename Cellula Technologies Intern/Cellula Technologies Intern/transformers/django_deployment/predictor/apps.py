from django.apps import AppConfig


class PredictorConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'predictor'

    def ready(self):
        """Initialize model manager on app startup"""
        from .model_manager import ModelManager
        try:
            manager = ModelManager()
            manager.initialize()
            print('✓ Model loaded successfully')
        except Exception as e:
            print(f'⚠ Warning: Model initialization failed: {e}')
