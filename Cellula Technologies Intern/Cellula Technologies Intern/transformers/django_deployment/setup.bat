@echo off
REM Quick start script for Django API deployment on Windows

echo === Video Theft Classification Django API Quick Start ===

REM Create virtual environment
echo Creating virtual environment...
python -m venv venv
call venv\Scripts\activate.bat

REM Install dependencies
echo Installing dependencies...
pip install -r requirements.txt

REM Run migrations
echo Running database migrations...
python manage.py migrate

REM Collect static files
echo Collecting static files...
python manage.py collectstatic --noinput

REM Create superuser
echo Creating superuser for admin access...
python manage.py createsuperuser

echo.
echo ✓ Setup complete!
echo.
echo To start the server, run:
echo   python manage.py runserver
echo.
echo Access the API at: http://localhost:8000
echo Admin interface: http://localhost:8000/admin
echo API docs: http://localhost:8000/api/
pause
