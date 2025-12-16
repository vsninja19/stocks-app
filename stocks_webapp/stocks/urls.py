from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('chart/', views.get_macd_chart, name='chart'),
    path('interactive-chart/', views.get_interactive_chart, name='interactive_chart'),
    path('stocks/', views.get_stock_list, name='stock_list'),
    path('suggested-buys/', views.get_suggested_buys, name='suggested_buys'),
    path('analysis-progress/', views.get_analysis_progress, name='analysis_progress'),
    path('stock-details/', views.get_stock_details, name='stock_details'),
    path('portfolio/', views.get_portfolio, name='portfolio'),
    path('buy-stock/', views.buy_stock, name='buy_stock'),
    path('sell-stock/', views.sell_stock, name='sell_stock'),
    path('reset-portfolio/', views.reset_portfolio, name='reset_portfolio'),
    path('trade-preview/', views.get_trade_preview, name='trade_preview'),
    path('run-backtest/', views.run_backtest, name='run_backtest'),
]