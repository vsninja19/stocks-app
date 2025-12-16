from django.db import models
from datetime import datetime

class Portfolio(models.Model):
    cash = models.FloatField(default=10000.0)
    created_at = models.DateTimeField(auto_now_add=True)
    
class Position(models.Model):
    portfolio = models.ForeignKey(Portfolio, on_delete=models.CASCADE)
    ticker = models.CharField(max_length=10)
    quantity = models.IntegerField()
    purchase_price = models.FloatField()
    purchase_date = models.DateTimeField(auto_now_add=True)
