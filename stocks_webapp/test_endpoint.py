#!/usr/bin/env python
import os
import sys
import django

# Add the project directory to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Set up Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'stockapp.settings')
django.setup()

from stocks.views import get_stock_details
from django.http import HttpRequest

# Create a mock request
request = HttpRequest()
request.method = 'GET'
request.GET = {'ticker': 'BHP.AX'}

try:
    response = get_stock_details(request)
    print("Status Code:", response.status_code)
    print("Response:", response.content.decode())
except Exception as e:
    print("Error:", str(e))
    import traceback
    traceback.print_exc()