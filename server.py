"""
Photo Optimizer Backend Server
==============================
A Flask server that runs the real Python photo analysis algorithm.
The mobile PWA sends photos here for processing.

Deployment options:
1. Render.com (free tier)
2. Railway.app (free tier)  
3. PythonAnywhere (free tier)
4. Heroku (paid)
5. Your own computer (for local testing)

Usage:
    pip install flask flask-cors opencv-python-headless numpy pillow imagehash
    python server.py
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
from PIL import Image
import imagehash
import base64
import io
import os
from dataclasses import dataclass, asdict
from typing import List, Optional
import traceback

app = Flask(__name__)
CORS(app)  # Allow cross-origin requests from PWA

# ============================================================================
# PHOTO ANALYSIS (Same as photo_optimizer_v3.py but simplified for server)
# ============================================================================

@dataclass
class PhotoResult:
    filename: str
    score: float
    sharpness: float
    brightness: float
    contrast: float
    face_count: int
    eye_score: float
    has_closed_eyes: bool
    has_blinking: bool
    is_blurry: bool
    phash: str
    group_id: int = 0
    is_best: bool = False
    duplicate_type: str = "original"
    thumbnail: str = ""  # Base64 encoded


class PhotoAnalyzer:
    """Full Python photo analyzer"""
    
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
    
    def analyze_from_bytes(self, image_bytes: bytes, filename: str) -> Optional[PhotoResult]:
        """Analyze a photo from raw bytes"""
        try:
            # Decode image
            nparr = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                return None
            
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            h, w = image.shape[:2]
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(50, 50))
            face_count = len(faces)
            
            # Calculate sharpness (face-weighted if faces detected)
            if face_count > 0:
                sharpness = self.calculate_face_sharpness(gray, faces)
            else:
                sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # Brightness and contrast
            brightness = float(np.mean(gray))
            contrast = float(np.std(gray))
            
            # Eye detection
            eye_score, has_closed_eyes, has_blinking = self.analyze_eyes(image, faces)
            
            # Blur detection
            is_blurry = sharpness < 100
            
            # Calculate pHash
            pil_image = Image.open(io.BytesIO(image_bytes))
            phash = str(imagehash.phash(pil_image))
            
            # Calculate overall score
            norm_sharpness = min(sharpness / 500, 1.0)
            brightness_score = 1.0 - abs(brightness - 127) / 127
            contrast_score = min(contrast / 60, 1.0)
            
            if face_count > 0:
                score = (
                    norm_sharpness * 0.30 +
                    eye_score * 0.35 +
                    brightness_score * 0.15 +
                    contrast_score * 0.10 +
                    min(face_count * 0.05, 0.10)
                )
                if has_closed_eyes:
                    score *= 0.6
                if has_blinking:
                    score *= 0.8
            else:
                score = (
                    norm_sharpness * 0.45 +
                    brightness_score * 0.30 +
                    contrast_score * 0.25
                )
            
            if is_blurry:
                score *= 0.7
            
            # Create thumbnail
            thumb_size = 300
            scale = thumb_size / max(h, w)
            thumb = cv2.resize(image, (int(w * scale), int(h * scale)))
            _, thumb_bytes = cv2.imencode('.jpg', thumb, [cv2.IMWRITE_JPEG_QUALITY, 75])
            thumbnail_b64 = base64.b64encode(thumb_bytes).decode('utf-8')
            
            return PhotoResult(
                filename=filename,
                score=round(score, 4),
                sharpness=round(sharpness, 2),
                brightness=round(brightness, 2),
                contrast=round(contrast, 2),
                face_count=face_count,
                eye_score=round(eye_score, 2),
                has_closed_eyes=has_closed_eyes,
                has_blinking=has_blinking,
                is_blurry=is_blurry,
                phash=phash,
                thumbnail=f"data:image/jpeg;base64,{thumbnail_b64}"
            )
            
        except Exception as e:
            print(f"Error analyzing {filename}: {e}")
            traceback.print_exc()
            return None
    
    def calculate_face_sharpness(self, gray, faces) -> float:
        """Calculate sharpness weighted toward face regions"""
        h, w = gray.shape
        
        # Create mask for face regions
        face_mask = np.zeros((h, w), dtype=np.uint8)
        for (x, y, fw, fh) in faces:
            # Expand face region slightly
            exp = 0.2
            exp_x = max(0, int(x - fw * exp))
            exp_y = max(0, int(y - fh * exp))
            exp_w = min(w - exp_x, int(fw * (1 + 2 * exp)))
            exp_h = min(h - exp_y, int(fh * (1 + 2 * exp)))
            face_mask[exp_y:exp_y+exp_h, exp_x:exp_x+exp_w] = 255
        
        # Calculate sharpness for face and non-face regions
        face_region = cv2.bitwise_and(gray, gray, mask=face_mask)
        face_sharpness = cv2.Laplacian(face_region, cv2.CV_64F).var()
        
        non_face_mask = cv2.bitwise_not(face_mask)
        non_face_region = cv2.bitwise_and(gray, gray, mask=non_face_mask)
        non_face_sharpness = cv2.Laplacian(non_face_region, cv2.CV_64F).var()
        
        # Weight face sharpness higher
        return face_sharpness * 0.7 + non_face_sharpness * 0.3
    
    def analyze_eyes(self, image, faces) -> tuple:
        """Analyze eye state for all faces"""
        if len(faces) == 0:
            return 1.0, False, False
        
        total_score = 0
        has_closed = False
        has_blink = False
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        for (x, y, w, h) in faces:
            # Look for eyes in upper half of face
            face_upper = gray[y:y+h//2, x:x+w]
            
            eyes = self.eye_cascade.detectMultiScale(
                face_upper, scaleFactor=1.1, minNeighbors=5, minSize=(15, 15)
            )
            
            if len(eyes) >= 2:
                # Both eyes detected - likely open
                total_score += 1.0
            elif len(eyes) == 1:
                # Only one eye - might be blinking
                total_score += 0.6
                has_blink = True
            else:
                # No eyes detected - likely closed or looking away
                total_score += 0.3
                has_closed = True
        
        avg_score = total_score / len(faces)
        return avg_score, has_closed, has_blink


def hash_distance(h1: str, h2: str) -> int:
    """Calculate Hamming distance between two hashes"""
    if not h1 or not h2:
        return 64
    try:
        return bin(int(h1, 16) ^ int(h2, 16)).count('1')
    except ValueError:
        return 64


def group_photos(results: List[PhotoResult], threshold: int = 12) -> List[List[PhotoResult]]:
    """Group similar photos using perceptual hash"""
    if not results:
        return []
    
    n = len(results)
    parent = list(range(n))
    
    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    
    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py
    
    # Group by hash similarity
    for i in range(n):
        for j in range(i + 1, n):
            if hash_distance(results[i].phash, results[j].phash) <= threshold:
                union(i, j)
    
    # Build groups
    groups_dict = {}
    for i in range(n):
        root = find(i)
        if root not in groups_dict:
            groups_dict[root] = []
        groups_dict[root].append(results[i])
    
    # Sort each group by score and mark best
    groups = []
    for group_id, (root, group) in enumerate(groups_dict.items()):
        group.sort(key=lambda x: x.score, reverse=True)
        group[0].is_best = True
        group[0].duplicate_type = "original"
        
        for i, r in enumerate(group):
            r.group_id = group_id + 1
            if i > 0:
                dist = hash_distance(group[0].phash, r.phash)
                if dist <= 4:
                    r.duplicate_type = "exact_duplicate"
                elif dist <= 8:
                    r.duplicate_type = "near_duplicate"
                else:
                    r.duplicate_type = "variant"
        
        groups.append(group)
    
    # Sort groups by size (largest first)
    groups.sort(key=len, reverse=True)
    
    return groups


# Initialize analyzer
analyzer = PhotoAnalyzer()


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.route('/')
def home():
    return jsonify({
        "status": "ok",
        "message": "Photo Optimizer API",
        "endpoints": {
            "/analyze": "POST - Analyze photos",
            "/health": "GET - Health check"
        }
    })


@app.route('/health')
def health():
    return jsonify({"status": "healthy"})


@app.route('/analyze', methods=['POST'])
def analyze_photos():
    """
    Analyze uploaded photos
    
    Expects multipart/form-data with files[] containing images
    Returns JSON with analysis results
    """
    try:
        if 'files[]' not in request.files:
            return jsonify({"error": "No files provided"}), 400
        
        files = request.files.getlist('files[]')
        
        if not files:
            return jsonify({"error": "No files provided"}), 400
        
        # Analyze each photo
        results = []
        for file in files:
            if file.filename:
                image_bytes = file.read()
                result = analyzer.analyze_from_bytes(image_bytes, file.filename)
                if result:
                    results.append(result)
        
        if not results:
            return jsonify({"error": "Could not analyze any photos"}), 400
        
        # Group similar photos
        groups = group_photos(results)
        
        # Calculate stats
        total = len(results)
        num_groups = len(groups)
        best_count = sum(1 for g in groups for r in g if r.is_best)
        closed_eyes = sum(1 for r in results if r.has_closed_eyes)
        blurry = sum(1 for r in results if r.is_blurry)
        
        # Convert to dict for JSON
        groups_data = []
        for group in groups:
            groups_data.append([asdict(r) for r in group])
        
        return jsonify({
            "success": True,
            "stats": {
                "total": total,
                "groups": num_groups,
                "best_count": best_count,
                "closed_eyes": closed_eyes,
                "blurry": blurry,
                "space_saved_percent": round((1 - best_count / total) * 100, 1) if total > 0 else 0
            },
            "groups": groups_data
        })
    
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ============================================================================
# RUN SERVER
# ============================================================================

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('DEBUG', 'false').lower() == 'true'
    
    print(f"""
    ╔══════════════════════════════════════════╗
    ║     Photo Optimizer API Server           ║
    ╠══════════════════════════════════════════╣
    ║  Local:   http://localhost:{port}          ║
    ║  Network: http://0.0.0.0:{port}            ║
    ╚══════════════════════════════════════════╝
    """)
    
    app.run(host='0.0.0.0', port=port, debug=debug)
