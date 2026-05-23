from django.shortcuts import render
from django.conf import settings
from django.utils import timezone
from django.core.files.storage import default_storage
from django.db import close_old_connections
from rest_framework.decorators import api_view, parser_classes
from rest_framework.response import Response
from rest_framework import status
from rest_framework.parsers import MultiPartParser, FormParser
import os
import shutil

from .models import Employee, Attendance
from .serializers import EmployeeSerializer, AttendanceSerializer
from .face_recognition import (
    capture_registration_images,
    start_attendance_camera,
    stop_attendance_camera,
    camera_running,
    get_face_embedding,
    load_embeddings,
    save_embeddings
)

@api_view(['GET', 'POST'])
@parser_classes([MultiPartParser, FormParser])
def employee_list(request):
    """
    GET: List all registered employees.
    POST: Create a new employee with standard single image upload.
    """
    if request.method == 'GET':
        employees = Employee.objects.all().order_by('id')
        serializer = EmployeeSerializer(employees, many=True)
        return Response(serializer.data)
    
    elif request.method == 'POST':
        serializer = EmployeeSerializer(data=request.data)
        if serializer.is_valid():
            employee = serializer.save()
            
            # Generate embedding for this uploaded file
            if employee.image:
                try:
                    img_path = employee.image.path
                    emb = get_face_embedding(img_path)
                    if emb is not None:
                        embeddings_dict = load_embeddings()
                        embeddings_dict[str(employee.id)] = [emb]
                        save_embeddings(embeddings_dict)
                except Exception as e:
                    print(f"Error computing embedding for uploaded image: {e}")
                    
            return Response(serializer.data, status=status.HTTP_201_CREATED)
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

@api_view(['GET'])
def attendance_list(request):
    """GET: List all attendance logs sorted by time descending."""
    attendance = Attendance.objects.all().order_by('-time')
    serializer = AttendanceSerializer(attendance, many=True)
    return Response(serializer.data)

@api_view(['POST'])
def register_employee(request):
    """
    POST: Register a new employee.
    Requires: name.
    If 'images' (multipart files) are uploaded, generate embeddings from them.
    Otherwise, open OpenCV webcam to capture 10 face frames in real-time.
    """
    name = request.data.get('name')
    if not name:
        return Response({"error": "Employee name is required."}, status=status.HTTP_400_BAD_REQUEST)
    
    # Create the Employee first to get a unique database ID
    employee = Employee.objects.create(name=name)
    
    # Check if files were uploaded
    uploaded_files = request.FILES.getlist('images') or request.FILES.getlist('image')
    
    if uploaded_files:
        # Option B: Uploaded images
        # Save first image as default
        employee.image = uploaded_files[0]
        employee.save()
        
        # Save all uploaded files to dataset folder and extract embeddings
        emp_dataset_dir = os.path.join(os.path.dirname(settings.BASE_DIR), 'dataset', f"{employee.id}_{name}")
        os.makedirs(emp_dataset_dir, exist_ok=True)
        
        emp_embeddings = []
        for idx, file in enumerate(uploaded_files):
            # Save file temporarily to extract embedding
            temp_name = default_storage.save(f"temp/{employee.id}_{idx}_{file.name}", file)
            temp_path = default_storage.path(temp_name)
            
            # Copy to dataset folder
            dest_name = f"uploaded_{idx}_{file.name}"
            dest_path = os.path.join(emp_dataset_dir, dest_name)
            shutil.copy(temp_path, dest_path)
            
            # Extract embedding
            emb = get_face_embedding(dest_path)
            if emb is not None:
                emp_embeddings.append(emb)
                
            # Clean up temp file
            try:
                default_storage.delete(temp_name)
            except Exception as e:
                print(f"Error deleting temp file: {e}")
                
        if len(emp_embeddings) == 0:
            # Clean up empty record on failure
            employee.delete()
            return Response({"error": "Could not extract face embeddings from the uploaded image(s)."}, status=status.HTTP_400_BAD_REQUEST)
            
        # Save embeddings
        embeddings_dict = load_embeddings()
        embeddings_dict[str(employee.id)] = emp_embeddings
        save_embeddings(embeddings_dict)
        
        serializer = EmployeeSerializer(employee)
        return Response({
            "status": "success",
            "message": f"Registered {name} with {len(emp_embeddings)} uploaded images.",
            "employee": serializer.data
        }, status=status.HTTP_201_CREATED)
        
    else:
        # Option A: Webcam Capture
        success, result_or_error = capture_registration_images(name, employee.id)
        if not success:
            # Clean up employee record on failure
            employee.delete()
            return Response({"error": result_or_error}, status=status.HTTP_400_BAD_REQUEST)
            
        # Update image path in database
        employee.image = result_or_error
        employee.save()
        
        serializer = EmployeeSerializer(employee)
        return Response({
            "status": "success",
            "message": f"Successfully captured faces and registered {name}.",
            "employee": serializer.data
        }, status=status.HTTP_201_CREATED)

@api_view(['POST', 'GET'])
def start_camera(request):
    """Start the real-time background webcam recognition system."""
    success, message = start_attendance_camera()
    if success:
        return Response({"status": "success", "message": message})
    else:
        return Response({"status": "error", "message": message}, status=status.HTTP_400_BAD_REQUEST)

@api_view(['POST', 'GET'])
def stop_camera(request):
    """Stop the running face recognition camera."""
    success, message = stop_attendance_camera()
    if success:
        return Response({"status": "success", "message": message})
    else:
        return Response({"status": "error", "message": message}, status=status.HTTP_400_BAD_REQUEST)

@api_view(['GET'])
def camera_status(request):
    """GET: Return status of webcam scanning thread."""
    return Response({
        "status": "success",
        "camera_running": camera_running
    })

@api_view(['GET'])
def stats_dashboard(request):
    """GET: Return analytics numbers for total, present, and absent employees."""
    today = timezone.now().date()
    total_employees = Employee.objects.count()
    
    # Calculate present employees: unique employees who marked attendance today
    present_employees = Attendance.objects.filter(time__date=today).values('employee').distinct().count()
    absent_employees = max(0, total_employees - present_employees)
    
    return Response({
        "total_employees": total_employees,
        "present_employees": present_employees,
        "absent_employees": absent_employees
    })

@api_view(['DELETE'])
def employee_detail(request, pk):
    """DELETE: Remove an employee, their image files, and their face embeddings."""
    try:
        employee = Employee.objects.get(pk=pk)
    except Employee.DoesNotExist:
        return Response({"error": "Employee not found."}, status=status.HTTP_404_NOT_FOUND)
        
    # Delete embeddings from embeddings.pkl
    embeddings_dict = load_embeddings()
    if str(pk) in embeddings_dict:
        del embeddings_dict[str(pk)]
        save_embeddings(embeddings_dict)
        
    # Delete dataset folder
    name = employee.name
    emp_dataset_dir = os.path.join(os.path.dirname(settings.BASE_DIR), 'dataset', f"{pk}_{name}")
    if os.path.exists(emp_dataset_dir):
        try:
            shutil.rmtree(emp_dataset_dir)
        except Exception as e:
            print(f"Error deleting dataset directory: {e}")
            
    # Delete profile image copy from media/employees/
    if employee.image:
        try:
            if os.path.exists(employee.image.path):
                os.remove(employee.image.path)
        except Exception as e:
            print(f"Error deleting image file: {e}")
            
    # Delete from DB
    employee.delete()
    return Response({"status": "success", "message": f"Successfully deleted {name} and their face credentials."})

@api_view(['DELETE'])
def attendance_detail(request, pk):
    """DELETE: Remove a specific attendance log entry."""
    try:
        log = Attendance.objects.get(pk=pk)
        log.delete()
        return Response({"status": "success", "message": "Attendance record deleted from database."})
    except Attendance.DoesNotExist:
        return Response({"error": "Record not found."}, status=status.HTTP_404_NOT_FOUND)