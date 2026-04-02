from django.db import models


class PredictionRequest(models.Model):
    """Store inference requests for audit and monitoring"""
    created_at = models.DateTimeField(auto_now_add=True)
    image_file = models.CharField(max_length=255, null=True, blank=True)
    video_file = models.CharField(max_length=255, null=True, blank=True)
    prediction_label = models.CharField(max_length=100)
    confidence = models.FloatField()
    all_probabilities = models.JSONField()
    processing_time_ms = models.FloatField()

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f'{self.prediction_label} ({self.confidence:.2%}) - {self.created_at}'
