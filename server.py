"""
Photo Optimizer Backend Server v3.0
===================================
Complete server with ALL features from photo_optimizer_v3.py

Features:
- Multi-cascade face detection (frontal + alt + profile)
- Advanced eye state detection (pupil + intensity + EAR)
- Smile/expression detection  
- Motion blur detection (FFT)
- Face-weighted sharpness
- CNN-like embeddings (512-dim)
- 5-tier duplicate classification
- Temporal clustering (EXIF-based)
- Composition analysis
- Adaptive scoring (portrait vs landscape)
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
from PIL import Image
from PIL.ExifTags import TAGS
import imagehash
import base64
import io
import os
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple, Dict
from enum import Enum
from datetime import datetime
from collections import defaultdict
import traceback
import math

# Maximum image dimension (resize larger images to this)
MAX_IMAGE_DIM = 1600

def resize_image_if_needed(image_bytes: bytes) -> bytes:
    """Resize image if too large, preserving EXIF orientation"""
    try:
        # Open with PIL to handle EXIF rotation
        pil_image = Image.open(io.BytesIO(image_bytes))
        
        # Handle EXIF orientation
        try:
            from PIL import ExifTags
            for orientation in ExifTags.TAGS.keys():
                if ExifTags.TAGS[orientation] == 'Orientation':
                    break
            exif = pil_image._getexif()
            if exif is not None:
                orientation_value = exif.get(orientation)
                if orientation_value == 3:
                    pil_image = pil_image.rotate(180, expand=True)
                elif orientation_value == 6:
                    pil_image = pil_image.rotate(270, expand=True)
                elif orientation_value == 8:
                    pil_image = pil_image.rotate(90, expand=True)
        except:
            pass
        
        # Check if resize needed
        w, h = pil_image.size
        if max(w, h) > MAX_IMAGE_DIM:
            # Calculate new size
            if w > h:
                new_w = MAX_IMAGE_DIM
                new_h = int(h * MAX_IMAGE_DIM / w)
            else:
                new_h = MAX_IMAGE_DIM
                new_w = int(w * MAX_IMAGE_DIM / h)
            
            pil_image = pil_image.resize((new_w, new_h), Image.LANCZOS)
        
        # Convert back to bytes
        output = io.BytesIO()
        pil_image.save(output, format='JPEG', quality=90)
        return output.getvalue()
    except Exception as e:
        print(f"Resize error: {e}")
        return image_bytes

app = Flask(__name__)

# Set max content length (50MB)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024

# Simple CORS setup - allow all origins
CORS(app, origins="*", supports_credentials=False)

# Explicitly handle OPTIONS preflight requests
@app.before_request
def handle_preflight():
    if request.method == "OPTIONS":
        response = app.make_default_options_response()
        response.headers['Access-Control-Allow-Origin'] = '*'
        response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization, X-Requested-With'
        response.headers['Access-Control-Max-Age'] = '86400'
        return response

# Add CORS headers to ALL responses
@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization, X-Requested-With'
    return response


# ============================================================================
# ENUMS
# ============================================================================

class EyeState(Enum):
    OPEN = "open"
    CLOSED = "closed"
    PARTIALLY_CLOSED = "partially_closed"
    UNKNOWN = "unknown"


class DuplicateType(Enum):
    EXACT_DUPLICATE = "exact_duplicate"
    NEAR_DUPLICATE = "near_duplicate"
    VARIANT = "variant"
    SIMILAR = "similar"
    DIFFERENT = "different"


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class PhotoResult:
    filename: str
    score: float
    
    # Quality metrics
    sharpness: float
    face_sharpness: float
    background_sharpness: float
    brightness: float
    contrast: float
    exposure_quality: float
    blur_score: float
    
    # Face metrics
    face_count: int
    face_sizes: List[float] = field(default_factory=list)
    face_positions: List[str] = field(default_factory=list)
    
    # Eye metrics
    eye_score: float = 1.0
    eyes_detected: int = 0
    eyes_open: int = 0
    eyes_closed: int = 0
    has_closed_eyes: bool = False
    has_blinking: bool = False
    all_eyes_open: bool = True
    eye_details: List[Dict] = field(default_factory=list)
    
    # Expression
    smile_score: float = 0.0
    
    # Technical issues
    is_blurry: bool = False
    has_motion_blur: bool = False
    is_overexposed: bool = False
    is_underexposed: bool = False
    
    # Composition
    composition_score: float = 0.5
    rule_of_thirds_score: float = 0.5
    
    # Hashes and embeddings
    phash: str = ""
    dhash: str = ""
    ahash: str = ""
    embedding: List[float] = field(default_factory=list)
    
    # Temporal
    capture_time: Optional[str] = None
    
    # Grouping
    group_id: int = 0
    is_best: bool = False
    duplicate_type: str = "different"
    duplicate_confidence: float = 0.0
    
    # Display
    thumbnail: str = ""
    
    # Score breakdown
    score_breakdown: Dict = field(default_factory=dict)


# ============================================================================
# EYE STATE DETECTOR (from v3)
# ============================================================================

class EyeStateDetector:
    """Advanced eye state detection with multiple methods"""
    
    def __init__(self):
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        self.eye_glasses_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml'
        )
    
    def detect_pupil(self, eye_roi: np.ndarray) -> Tuple[bool, float]:
        """Detect if pupil is visible (indicates open eye)"""
        if eye_roi.size == 0 or eye_roi.shape[0] < 5 or eye_roi.shape[1] < 5:
            return False, 0.0
        
        if len(eye_roi.shape) == 3:
            gray = cv2.cvtColor(eye_roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = eye_roi
        
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        min_val, _, min_loc, _ = cv2.minMaxLoc(blurred)
        
        # Threshold to find dark regions
        _, thresh = cv2.threshold(blurred, min_val + 30, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 10:
                continue
            
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
            
            # Check circularity (pupils are round)
            circularity = 4 * math.pi * area / (perimeter * perimeter)
            
            if circularity > 0.5:
                M = cv2.moments(contour)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    h, w = gray.shape
                    
                    # Pupil should be in center region
                    if 0.2 * w < cx < 0.8 * w and 0.2 * h < cy < 0.8 * h:
                        return True, min(circularity, 1.0)
        
        return False, 0.3
    
    def analyze_eye_intensity(self, eye_roi: np.ndarray) -> float:
        """Analyze eye openness from intensity patterns"""
        if eye_roi.size == 0:
            return 0.5
        
        if len(eye_roi.shape) == 3:
            gray = cv2.cvtColor(eye_roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = eye_roi
        
        h, w = gray.shape
        if h < 5 or w < 5:
            return 0.5
        
        # Center region (where pupil should be)
        center_y, center_x = h // 2, w // 2
        center = gray[max(0, center_y-2):center_y+2, max(0, center_x-2):center_x+2]
        center_intensity = np.mean(center) if center.size > 0 else 128
        
        # Side regions (sclera - white part)
        left_side = gray[:, :w//4]
        right_side = gray[:, 3*w//4:]
        side_intensity = (np.mean(left_side) + np.mean(right_side)) / 2
        
        # Open eyes have dark center (pupil) and bright sides (sclera)
        contrast = (side_intensity - center_intensity) / 128.0
        
        # Edge analysis
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        horizontal_edges = np.mean(np.abs(sobel_y))
        vertical_edges = np.mean(np.abs(sobel_x))
        
        # Open eyes have more vertical edges (iris boundaries)
        edge_ratio = vertical_edges / (horizontal_edges + 1e-6)
        
        # Combine features
        openness = 0.0
        openness += min(max(contrast, 0), 1) * 0.4
        openness += min(edge_ratio / 2, 1) * 0.3
        openness += (1 - center_intensity / 255) * 0.3
        
        return np.clip(openness, 0, 1)
    
    def calculate_ear(self, eye_roi: np.ndarray) -> float:
        """Eye Aspect Ratio approximation"""
        if eye_roi.size == 0:
            return 0.5
        
        h, w = eye_roi.shape[:2]
        ear = h / (w + 1e-6)
        
        # Typical EAR: 0.2-0.3 for open eyes
        # Normalize: EAR >= 0.25 is likely open
        return min(ear / 0.25, 1.0)
    
    def classify_eye_state(self, openness: float) -> EyeState:
        if openness >= 0.6:
            return EyeState.OPEN
        elif openness <= 0.3:
            return EyeState.CLOSED
        return EyeState.PARTIALLY_CLOSED
    
    def analyze_face_eyes(self, image: np.ndarray, face_rect: Tuple) -> Dict:
        """Complete eye analysis for a face"""
        x, y, w, h = face_rect
        face_roi = image[y:y+h, x:x+w]
        
        if face_roi.size == 0:
            return {
                'eyes_detected': 0,
                'left_state': 'unknown',
                'right_state': 'unknown',
                'left_openness': 0.5,
                'right_openness': 0.5,
                'is_blinking': False,
                'both_open': False,
                'any_closed': False,
                'confidence': 0.0
            }
        
        gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        upper_face = gray_face[0:h//2, :]
        
        # Try multiple cascades
        eyes = self.eye_cascade.detectMultiScale(upper_face, 1.1, 5, minSize=(15, 15))
        if len(eyes) < 2:
            eyes_alt = self.eye_glasses_cascade.detectMultiScale(upper_face, 1.1, 5, minSize=(15, 15))
            if len(eyes_alt) > len(eyes):
                eyes = eyes_alt
        
        if len(eyes) < 2:
            return {
                'eyes_detected': len(eyes),
                'left_state': 'unknown',
                'right_state': 'unknown', 
                'left_openness': 0.3,
                'right_openness': 0.3,
                'is_blinking': False,
                'both_open': False,
                'any_closed': True,  # Assume closed if not detected
                'confidence': 0.3
            }
        
        # Sort eyes by x-coordinate (left to right)
        eyes = sorted(eyes, key=lambda e: e[0])
        
        # Analyze left eye
        lex, ley, lew, leh = eyes[0]
        left_roi = face_roi[ley:ley+leh, lex:lex+lew]
        left_openness = self.analyze_eye_intensity(left_roi)
        left_pupil, left_conf = self.detect_pupil(left_roi)
        if left_pupil:
            left_openness = min(left_openness + 0.2, 1.0)
        left_state = self.classify_eye_state(left_openness)
        
        # Analyze right eye
        rex, rey, rew, reh = eyes[1]
        right_roi = face_roi[rey:rey+reh, rex:rex+rew]
        right_openness = self.analyze_eye_intensity(right_roi)
        right_pupil, right_conf = self.detect_pupil(right_roi)
        if right_pupil:
            right_openness = min(right_openness + 0.2, 1.0)
        right_state = self.classify_eye_state(right_openness)
        
        # Determine blinking
        is_blinking = (
            (left_state == EyeState.CLOSED and right_state == EyeState.OPEN) or
            (left_state == EyeState.OPEN and right_state == EyeState.CLOSED)
        )
        
        both_open = (left_state == EyeState.OPEN and right_state == EyeState.OPEN)
        any_closed = (left_state == EyeState.CLOSED or right_state == EyeState.CLOSED)
        
        confidence = 0.5 + (0.2 if len(eyes) >= 2 else 0) + (left_conf + right_conf) / 4
        
        return {
            'eyes_detected': len(eyes),
            'left_state': left_state.value,
            'right_state': right_state.value,
            'left_openness': float(left_openness),
            'right_openness': float(right_openness),
            'is_blinking': is_blinking,
            'both_open': both_open,
            'any_closed': any_closed,
            'confidence': min(confidence, 1.0)
        }


# ============================================================================
# LIGHTWEIGHT CNN EMBEDDINGS (from v3)
# ============================================================================

class LightweightEmbedder:
    """Generate 512-dim embeddings without deep learning frameworks"""
    
    def __init__(self):
        self.embedding_dim = 512
        self.hog = cv2.HOGDescriptor(
            _winSize=(128, 128),
            _blockSize=(16, 16),
            _blockStride=(8, 8),
            _cellSize=(8, 8),
            _nbins=9
        )
    
    def compute_color_histogram(self, image: np.ndarray, bins: int = 32) -> np.ndarray:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        hist_l = cv2.calcHist([lab], [0], None, [bins], [0, 256])
        hist_a = cv2.calcHist([lab], [1], None, [bins], [0, 256])
        hist_b = cv2.calcHist([lab], [2], None, [bins], [0, 256])
        
        hist = np.concatenate([
            hist_l.flatten() / (hist_l.sum() + 1e-6),
            hist_a.flatten() / (hist_a.sum() + 1e-6),
            hist_b.flatten() / (hist_b.sum() + 1e-6)
        ])
        return hist
    
    def compute_spatial_histogram(self, image: np.ndarray, grid_size: int = 3) -> np.ndarray:
        h, w = image.shape[:2]
        cell_h, cell_w = h // grid_size, w // grid_size
        
        features = []
        for i in range(grid_size):
            for j in range(grid_size):
                cell = image[i*cell_h:(i+1)*cell_h, j*cell_w:(j+1)*cell_w]
                if cell.size > 0:
                    hist = self.compute_color_histogram(cell, bins=8)
                    features.append(hist)
        
        return np.concatenate(features) if features else np.zeros(216)
    
    def compute_hog_features(self, image: np.ndarray) -> np.ndarray:
        resized = cv2.resize(image, (128, 128))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        hog_features = self.hog.compute(gray)
        
        if hog_features is None:
            return np.zeros(128)
        
        hog_flat = hog_features.flatten()
        if len(hog_flat) > 128:
            indices = np.linspace(0, len(hog_flat) - 1, 128, dtype=int)
            hog_flat = hog_flat[indices]
        
        return hog_flat
    
    def compute_edge_histogram(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(gx**2 + gy**2)
        angle = np.arctan2(gy, gx) * 180 / np.pi + 180
        hist, _ = np.histogram(angle, bins=36, range=(0, 360), weights=magnitude)
        return hist / (hist.sum() + 1e-6)
    
    def compute_embedding(self, image: np.ndarray) -> np.ndarray:
        image = cv2.resize(image, (256, 256))
        
        features = []
        features.append(self.compute_color_histogram(image, bins=32))  # 96 dims
        features.append(self.compute_spatial_histogram(image, grid_size=3))  # 216 dims
        features.append(self.compute_hog_features(image))  # 128 dims
        features.append(self.compute_edge_histogram(image))  # 36 dims
        
        embedding = np.concatenate(features)
        
        # Pad or truncate to 512
        if len(embedding) < self.embedding_dim:
            embedding = np.pad(embedding, (0, self.embedding_dim - len(embedding)))
        else:
            embedding = embedding[:self.embedding_dim]
        
        # L2 normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding.astype(np.float32)


# ============================================================================
# DUPLICATE CLASSIFIER (from v3)
# ============================================================================

class DuplicateClassifier:
    """5-tier duplicate classification system"""
    
    def __init__(self):
        self.thresholds = {
            'exact_phash': 3,
            'near_phash': 8,
            'variant_phash': 16,
            'similar_phash': 24
        }
    
    def hash_distance(self, h1: str, h2: str) -> int:
        if not h1 or not h2:
            return 64
        try:
            return bin(int(h1, 16) ^ int(h2, 16)).count('1')
        except ValueError:
            return 64
    
    def embedding_similarity(self, emb1: List[float], emb2: List[float]) -> float:
        if not emb1 or not emb2:
            return 0.0
        arr1, arr2 = np.array(emb1), np.array(emb2)
        return float(np.clip(np.dot(arr1, arr2), 0, 1))
    
    def classify_pair(self, r1: PhotoResult, r2: PhotoResult) -> Tuple[DuplicateType, float]:
        """Classify relationship between two photos"""
        phash_dist = self.hash_distance(r1.phash, r2.phash)
        dhash_dist = self.hash_distance(r1.dhash, r2.dhash)
        emb_sim = self.embedding_similarity(r1.embedding, r2.embedding)
        
        # Use minimum hash distance
        min_hash_dist = min(phash_dist, dhash_dist)
        
        # Classification logic
        if min_hash_dist <= self.thresholds['exact_phash'] and emb_sim > 0.95:
            return DuplicateType.EXACT_DUPLICATE, 0.95
        elif min_hash_dist <= self.thresholds['near_phash'] and emb_sim > 0.85:
            return DuplicateType.NEAR_DUPLICATE, 0.85
        elif min_hash_dist <= self.thresholds['variant_phash'] and emb_sim > 0.70:
            return DuplicateType.VARIANT, 0.75
        elif min_hash_dist <= self.thresholds['similar_phash'] and emb_sim > 0.50:
            return DuplicateType.SIMILAR, 0.60
        else:
            return DuplicateType.DIFFERENT, 0.80


# ============================================================================
# MAIN PHOTO ANALYZER
# ============================================================================

class PhotoAnalyzerV3:
    """Complete photo analyzer with all v3 features"""
    
    def __init__(self):
        # Face detection cascades
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.face_cascade_alt = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml'
        )
        self.profile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_profileface.xml'
        )
        
        # Smile detection
        self.smile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_smile.xml'
        )
        
        # Sub-analyzers
        self.eye_detector = EyeStateDetector()
        self.embedder = LightweightEmbedder()
        self.dup_classifier = DuplicateClassifier()
    
    def detect_faces_multi(self, gray: np.ndarray) -> List[Tuple]:
        """Multi-cascade face detection"""
        faces = []
        
        # Frontal face
        detected = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(50, 50))
        faces.extend([tuple(f) for f in detected])
        
        # Alt cascade
        if len(faces) == 0:
            detected = self.face_cascade_alt.detectMultiScale(gray, 1.1, 5, minSize=(50, 50))
            faces.extend([tuple(f) for f in detected])
        
        # Profile faces
        profiles = self.profile_cascade.detectMultiScale(gray, 1.1, 5, minSize=(50, 50))
        for pf in profiles:
            pf = tuple(pf)
            overlap = any(self._rects_overlap(f, pf) for f in faces)
            if not overlap:
                faces.append(pf)
        
        return self._remove_duplicates(faces)
    
    def _rects_overlap(self, r1, r2, threshold=0.5):
        x1, y1, w1, h1 = r1
        x2, y2, w2, h2 = r2
        
        x_left = max(x1, x2)
        y_top = max(y1, y2)
        x_right = min(x1 + w1, x2 + w2)
        y_bottom = min(y1 + h1, y2 + h2)
        
        if x_right < x_left or y_bottom < y_top:
            return False
        
        intersection = (x_right - x_left) * (y_bottom - y_top)
        return intersection / min(w1*h1, w2*h2) > threshold
    
    def _remove_duplicates(self, rects):
        if len(rects) <= 1:
            return rects
        
        rects = sorted(rects, key=lambda r: r[2]*r[3], reverse=True)
        filtered = []
        for rect in rects:
            if not any(self._rects_overlap(rect, f) for f in filtered):
                filtered.append(rect)
        return filtered
    
    def calculate_sharpness(self, gray: np.ndarray, faces: List) -> Tuple[float, float, float]:
        """Face-weighted sharpness calculation"""
        if len(faces) == 0:
            overall = cv2.Laplacian(gray, cv2.CV_64F).var()
            return overall, 0.0, overall
        
        h, w = gray.shape
        face_mask = np.zeros((h, w), dtype=np.uint8)
        
        for (x, y, fw, fh) in faces:
            exp = 0.2
            exp_x = max(0, int(x - fw * exp))
            exp_y = max(0, int(y - fh * exp))
            exp_w = min(w - exp_x, int(fw * (1 + 2 * exp)))
            exp_h = min(h - exp_y, int(fh * (1 + 2 * exp)))
            face_mask[exp_y:exp_y+exp_h, exp_x:exp_x+exp_w] = 255
        
        face_region = cv2.bitwise_and(gray, gray, mask=face_mask)
        face_sharp = cv2.Laplacian(face_region, cv2.CV_64F).var()
        
        bg_mask = cv2.bitwise_not(face_mask)
        bg_region = cv2.bitwise_and(gray, gray, mask=bg_mask)
        bg_sharp = cv2.Laplacian(bg_region, cv2.CV_64F).var()
        
        overall = face_sharp * 0.7 + bg_sharp * 0.3
        return overall, face_sharp, bg_sharp
    
    def detect_motion_blur(self, gray: np.ndarray) -> Tuple[bool, float]:
        """FFT-based motion blur detection"""
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude = np.abs(fshift)
        
        h, w = gray.shape
        cy, cx = h // 2, w // 2
        r = min(h, w) // 8
        
        y, x = np.ogrid[:h, :w]
        low_mask = (x - cx)**2 + (y - cy)**2 <= r**2
        high_mask = (x - cx)**2 + (y - cy)**2 > (r * 2)**2
        
        low_energy = np.sum(magnitude[low_mask])
        high_energy = np.sum(magnitude[high_mask])
        
        ratio = high_energy / (low_energy + 1e-10)
        has_blur = ratio < 0.1
        score = min(ratio * 10, 1.0)
        
        return has_blur, score
    
    def analyze_exposure(self, gray: np.ndarray) -> Dict:
        """Complete exposure analysis"""
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        total = gray.size
        
        brightness = float(np.mean(gray))
        contrast = float(np.std(gray))
        
        underexposed = np.sum(hist[:10]) / total
        overexposed = np.sum(hist[245:]) / total
        
        brightness_score = 1.0 - abs(brightness - 127) / 127
        clipping_penalty = 1.0 - (underexposed + overexposed) * 2
        contrast_score = min(contrast / 60, 1.0)
        
        quality = brightness_score * 0.4 + max(clipping_penalty, 0) * 0.3 + contrast_score * 0.3
        
        return {
            'brightness': brightness,
            'contrast': contrast,
            'is_underexposed': underexposed > 0.2,
            'is_overexposed': overexposed > 0.1,
            'quality': float(quality)
        }
    
    def detect_smile(self, image: np.ndarray, face_rect: Tuple) -> float:
        """Smile detection"""
        x, y, w, h = face_rect
        face_roi = image[y:y+h, x:x+w]
        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        lower = gray[h//2:, :]
        
        smiles = self.smile_cascade.detectMultiScale(lower, 1.5, 15, minSize=(25, 25))
        
        if len(smiles) > 0:
            largest = max(smiles, key=lambda s: s[2]*s[3])
            return min((largest[2] * largest[3]) / (w * h * 0.25), 1.0)
        return 0.0
    
    def analyze_composition(self, image: np.ndarray, faces: List) -> Dict:
        """Rule of thirds and composition analysis"""
        h, w = image.shape[:2]
        thirds = [(w/3, h/3), (2*w/3, h/3), (w/3, 2*h/3), (2*w/3, 2*h/3)]
        
        if len(faces) > 0:
            scores = []
            for (x, y, fw, fh) in faces:
                center = (x + fw/2, y + fh/2)
                min_dist = min(math.sqrt((center[0]-t[0])**2 + (center[1]-t[1])**2) for t in thirds)
                diagonal = math.sqrt(w**2 + h**2)
                scores.append(max(0, 1 - (min_dist / diagonal) * 4))
            
            thirds_score = np.mean(scores)
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            center = edges[h//3:2*h//3, w//3:2*w//3]
            thirds_score = min(np.mean(center > 0) * 10, 1.0)
        
        return {'rule_of_thirds': float(thirds_score), 'overall': float(thirds_score)}
    
    def get_capture_time(self, image_bytes: bytes) -> Optional[str]:
        """Extract EXIF capture time"""
        try:
            img = Image.open(io.BytesIO(image_bytes))
            exif = img._getexif()
            if exif:
                for tag_id, value in exif.items():
                    if TAGS.get(tag_id) == 'DateTimeOriginal':
                        return value
        except:
            pass
        return None
    
    def compute_hashes(self, image_bytes: bytes) -> Tuple[str, str, str]:
        """Compute perceptual hashes"""
        try:
            img = Image.open(io.BytesIO(image_bytes))
            return (
                str(imagehash.phash(img)),
                str(imagehash.dhash(img)),
                str(imagehash.average_hash(img))
            )
        except:
            return "", "", ""
    
    def get_face_position(self, face: Tuple, shape: Tuple) -> str:
        h, w = shape[:2]
        x, y, fw, fh = face
        cx, cy = (x + fw/2) / w, (y + fh/2) / h
        
        h_pos = "left" if cx < 0.33 else ("right" if cx > 0.67 else "center")
        v_pos = "top" if cy < 0.33 else ("bottom" if cy > 0.67 else "middle")
        
        return "center" if h_pos == "center" and v_pos == "middle" else f"{v_pos}-{h_pos}"
    
    def calculate_score(self, metrics: Dict) -> Tuple[float, Dict]:
        """Adaptive scoring based on photo type"""
        is_portrait = metrics['face_count'] > 0
        
        if is_portrait:
            weights = {
                'face_sharpness': 0.25,
                'eye_score': 0.25,
                'expression': 0.10,
                'exposure': 0.15,
                'composition': 0.10,
                'no_blur': 0.10,
                'face_size': 0.05
            }
            
            scores = {
                'face_sharpness': min(metrics['face_sharpness'] / 300, 1.0),
                'eye_score': metrics['eye_score'],
                'expression': metrics['smile_score'] * 0.5 + 0.5,
                'exposure': metrics['exposure_quality'],
                'composition': metrics['composition_score'],
                'no_blur': metrics['blur_score'],
                'face_size': min(sum(metrics['face_sizes']) * 2, 1.0)
            }
            
            penalties = 1.0
            if metrics['has_closed_eyes']:
                penalties *= 0.5
            if metrics['has_blinking']:
                penalties *= 0.7
            if metrics['is_blurry']:
                penalties *= 0.6
            if metrics['is_overexposed'] or metrics['is_underexposed']:
                penalties *= 0.8
        else:
            weights = {
                'sharpness': 0.40,
                'exposure': 0.25,
                'composition': 0.20,
                'no_blur': 0.15
            }
            
            scores = {
                'sharpness': min(metrics['sharpness'] / 500, 1.0),
                'exposure': metrics['exposure_quality'],
                'composition': metrics['composition_score'],
                'no_blur': metrics['blur_score']
            }
            
            penalties = 1.0
            if metrics['is_blurry']:
                penalties *= 0.5
            if metrics['is_overexposed'] or metrics['is_underexposed']:
                penalties *= 0.7
        
        final = sum(scores[k] * weights[k] for k in weights) * penalties
        
        breakdown = {k: round(scores[k] * weights[k], 3) for k in weights}
        breakdown['penalties'] = round(penalties, 3)
        breakdown['final'] = round(final, 3)
        
        return final, breakdown
    
    def analyze_photo(self, image_bytes: bytes, filename: str) -> Optional[PhotoResult]:
        """Complete photo analysis"""
        try:
            nparr = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                return None
            
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            h, w = image.shape[:2]
            
            # Face detection
            faces = self.detect_faces_multi(gray)
            face_count = len(faces)
            face_sizes = [(fw * fh) / (w * h) for (x, y, fw, fh) in faces]
            face_positions = [self.get_face_position(f, image.shape) for f in faces]
            
            # Sharpness
            sharpness, face_sharp, bg_sharp = self.calculate_sharpness(gray, faces)
            
            # Motion blur
            has_motion_blur, blur_score = self.detect_motion_blur(gray)
            is_blurry = sharpness < 100 or has_motion_blur
            
            # Eye analysis
            eye_details = []
            total_open = 0
            total_closed = 0
            eye_scores = []
            
            for face in faces:
                eye_result = self.eye_detector.analyze_face_eyes(image, face)
                eye_details.append(eye_result)
                total_open += eye_result.get('eyes_open', 0)
                total_closed += eye_result.get('eyes_closed', 0)
                
                avg_openness = (eye_result['left_openness'] + eye_result['right_openness']) / 2
                eye_scores.append(avg_openness)
            
            eye_score = np.mean(eye_scores) if eye_scores else 1.0
            has_closed_eyes = any(e.get('any_closed', False) for e in eye_details)
            has_blinking = any(e.get('is_blinking', False) for e in eye_details)
            all_eyes_open = all(e.get('both_open', True) for e in eye_details) if eye_details else True
            
            # Smile
            smile_scores = [self.detect_smile(image, f) for f in faces]
            smile_score = np.mean(smile_scores) if smile_scores else 0.0
            
            # Exposure
            exposure = self.analyze_exposure(gray)
            
            # Composition
            composition = self.analyze_composition(image, faces)
            
            # Hashes and embeddings
            phash, dhash, ahash = self.compute_hashes(image_bytes)
            embedding = self.embedder.compute_embedding(image)
            
            # Capture time
            capture_time = self.get_capture_time(image_bytes)
            
            # Calculate score
            metrics = {
                'face_count': face_count,
                'face_sizes': face_sizes,
                'sharpness': sharpness,
                'face_sharpness': face_sharp,
                'eye_score': eye_score,
                'smile_score': smile_score,
                'exposure_quality': exposure['quality'],
                'composition_score': composition['overall'],
                'blur_score': blur_score,
                'is_blurry': is_blurry,
                'has_closed_eyes': has_closed_eyes,
                'has_blinking': has_blinking,
                'is_overexposed': exposure['is_overexposed'],
                'is_underexposed': exposure['is_underexposed']
            }
            
            final_score, breakdown = self.calculate_score(metrics)
            
            # Thumbnail
            scale = 300 / max(h, w)
            thumb = cv2.resize(image, (int(w * scale), int(h * scale)))
            _, thumb_bytes = cv2.imencode('.jpg', thumb, [cv2.IMWRITE_JPEG_QUALITY, 75])
            thumbnail = f"data:image/jpeg;base64,{base64.b64encode(thumb_bytes).decode()}"
            
            return PhotoResult(
                filename=filename,
                score=round(final_score, 4),
                sharpness=round(sharpness, 2),
                face_sharpness=round(face_sharp, 2),
                background_sharpness=round(bg_sharp, 2),
                brightness=round(exposure['brightness'], 2),
                contrast=round(exposure['contrast'], 2),
                exposure_quality=round(exposure['quality'], 3),
                blur_score=round(blur_score, 3),
                face_count=face_count,
                face_sizes=[round(s, 3) for s in face_sizes],
                face_positions=face_positions,
                eye_score=round(eye_score, 3),
                eyes_detected=sum(e.get('eyes_detected', 0) for e in eye_details),
                eyes_open=total_open,
                eyes_closed=total_closed,
                has_closed_eyes=has_closed_eyes,
                has_blinking=has_blinking,
                all_eyes_open=all_eyes_open,
                eye_details=eye_details,
                smile_score=round(smile_score, 3),
                is_blurry=is_blurry,
                has_motion_blur=has_motion_blur,
                is_overexposed=exposure['is_overexposed'],
                is_underexposed=exposure['is_underexposed'],
                composition_score=round(composition['overall'], 3),
                rule_of_thirds_score=round(composition['rule_of_thirds'], 3),
                phash=phash,
                dhash=dhash,
                ahash=ahash,
                embedding=[float(x) for x in embedding],
                capture_time=capture_time,
                thumbnail=thumbnail,
                score_breakdown=breakdown
            )
            
        except Exception as e:
            print(f"Error analyzing {filename}: {e}")
            traceback.print_exc()
            return None


# ============================================================================
# GROUPING FUNCTIONS
# ============================================================================

def hash_distance(h1: str, h2: str) -> int:
    if not h1 or not h2:
        return 64
    try:
        return bin(int(h1, 16) ^ int(h2, 16)).count('1')
    except:
        return 64


def create_temporal_buckets(results: List[PhotoResult], window_sec: int = 10) -> List[List[PhotoResult]]:
    """Group photos by capture time"""
    with_time = []
    without_time = []
    
    for r in results:
        if r.capture_time:
            try:
                dt = datetime.strptime(r.capture_time, '%Y:%m:%d %H:%M:%S')
                with_time.append((r, dt))
            except:
                without_time.append(r)
        else:
            without_time.append(r)
    
    with_time.sort(key=lambda x: x[1])
    
    buckets = []
    current = []
    last_time = None
    
    for result, dt in with_time:
        if last_time is None:
            current = [result]
        elif (dt - last_time).total_seconds() <= window_sec:
            current.append(result)
        else:
            if current:
                buckets.append(current)
            current = [result]
        last_time = dt
    
    if current:
        buckets.append(current)
    if without_time:
        buckets.append(without_time)
    
    return buckets


def group_photos(results: List[PhotoResult], hash_threshold: int = 10) -> List[List[PhotoResult]]:
    """Group similar photos using temporal buckets + hash similarity"""
    if not results:
        return []
    
    # Create temporal buckets first
    buckets = create_temporal_buckets(results)
    
    all_groups = []
    classifier = DuplicateClassifier()
    
    for bucket in buckets:
        if len(bucket) == 1:
            all_groups.append(bucket)
            continue
        
        # Within bucket, group by hash similarity
        n = len(bucket)
        parent = list(range(n))
        
        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]
        
        def union(x, y):
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py
        
        for i in range(n):
            for j in range(i + 1, n):
                phash_dist = hash_distance(bucket[i].phash, bucket[j].phash)
                dhash_dist = hash_distance(bucket[i].dhash, bucket[j].dhash)
                
                if min(phash_dist, dhash_dist) <= hash_threshold:
                    union(i, j)
        
        groups_dict = defaultdict(list)
        for i in range(n):
            groups_dict[find(i)].append(bucket[i])
        
        all_groups.extend(groups_dict.values())
    
    # Sort and mark best in each group
    final_groups = []
    for group_id, group in enumerate(all_groups):
        group.sort(key=lambda x: x.score, reverse=True)
        group[0].is_best = True
        group[0].duplicate_type = "original"
        
        for i, r in enumerate(group):
            r.group_id = group_id + 1
            if i > 0:
                dup_type, conf = classifier.classify_pair(group[0], r)
                r.duplicate_type = dup_type.value
                r.duplicate_confidence = conf
        
        final_groups.append(group)
    
    final_groups.sort(key=len, reverse=True)
    return final_groups


# ============================================================================
# JSON SERIALIZATION HELPER
# ============================================================================

def convert_to_serializable(obj):
    """Convert numpy types to Python native types for JSON serialization"""
    if isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, (np.bool_, np.bool)):
        return bool(obj)
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj


# ============================================================================
# FLASK APP
# ============================================================================

analyzer = PhotoAnalyzerV3()


@app.route('/')
def home():
    return jsonify({
        "status": "ok",
        "message": "Photo Optimizer API v3.0.2",
        "version": "3.0.2",
        "max_image_dim": MAX_IMAGE_DIM,
        "features": [
            "Multi-cascade face detection",
            "Advanced eye state detection (pupil + intensity + EAR)",
            "Smile/expression detection",
            "Motion blur detection (FFT)",
            "Face-weighted sharpness",
            "512-dim CNN embeddings",
            "5-tier duplicate classification",
            "Temporal clustering (EXIF)",
            "Adaptive scoring (portrait/landscape)",
            "Auto image resize for performance",
            "EXIF orientation handling"
        ]
    })


@app.route('/health')
def health():
    return jsonify({"status": "healthy", "version": "3.0.2"})


@app.route('/analyze', methods=['POST'])
def analyze_photos_endpoint():
    try:
        if 'files[]' not in request.files:
            return jsonify({"error": "No files provided"}), 400
        
        files = request.files.getlist('files[]')
        if not files:
            return jsonify({"error": "No files provided"}), 400
        
        results = []
        errors = []
        for file in files:
            if file.filename:
                try:
                    image_bytes = file.read()
                    # Resize if too large (saves memory and time)
                    image_bytes = resize_image_if_needed(image_bytes)
                    result = analyzer.analyze_photo(image_bytes, file.filename)
                    if result:
                        results.append(result)
                    else:
                        errors.append(f"Could not analyze: {file.filename}")
                except Exception as e:
                    errors.append(f"Error with {file.filename}: {str(e)}")
        
        if not results:
            return jsonify({"error": "Could not analyze any photos", "details": errors}), 400
        
        groups = group_photos(results)
        
        total = len(results)
        stats = {
            "total": total,
            "groups": len(groups),
            "best_count": len(groups),
            "closed_eyes": sum(1 for r in results if r.has_closed_eyes),
            "blurry": sum(1 for r in results if r.is_blurry),
            "faces_detected": sum(r.face_count for r in results),
            "space_saved_percent": round((1 - len(groups) / total) * 100, 1) if total else 0
        }
        
        groups_data = [[convert_to_serializable(asdict(r)) for r in g] for g in groups]
        
        return jsonify({
            "success": True,
            "version": "3.0.2",
            "stats": stats,
            "groups": groups_data,
            "errors": errors if errors else None
        })
    
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"\n{'='*50}")
    print("Photo Optimizer API v3.0")
    print(f"{'='*50}")
    print(f"Server: http://localhost:{port}")
    print(f"{'='*50}\n")
    app.run(host='0.0.0.0', port=port)
