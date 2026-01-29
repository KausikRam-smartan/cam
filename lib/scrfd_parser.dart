/// SCRFD Output Format Examples and Parsers
/// 
/// This file contains example parsers for common SCRFD output formats.
/// Use ModelInspector to determine which format your model uses, then
/// adapt the appropriate parser for your implementation.

import 'dart:math' as math;

class SCRFDParsers {
  
  /// Parser for Format A: Simple anchor-free format
  /// 
  /// Output structure:
  /// - Output 0: [1, N, 4] - Bounding boxes (x1, y1, x2, y2) normalized 0-1
  /// - Output 1: [1, N, 1] - Confidence scores
  /// - Output 2: [1, N, 10] - Landmarks (5 points × 2 coords) normalized 0-1
  /// 
  /// N is typically number of detections (e.g., 100, 1000)
  static Map<String, dynamic>? parseFormatA(
    Map<int, Object> outputs,
    int imageWidth,
    int imageHeight,
    {double confidenceThreshold = 0.5}
  ) {
    try {
      final bboxes = outputs[0] as List;     // [1, N, 4]
      final scores = outputs[1] as List;     // [1, N, 1]
      final landmarks = outputs[2] as List;  // [1, N, 10]
      
      double bestScore = 0.0;
      int bestIdx = -1;
      
      // Find best detection
      final numDetections = scores[0].length;
      for (int i = 0; i < numDetections; i++) {
        final score = scores[0][i] is List ? scores[0][i][0] : scores[0][i];
        if (score > bestScore && score > confidenceThreshold) {
          bestScore = score.toDouble();
          bestIdx = i;
        }
      }
      
      if (bestIdx == -1) return null;
      
      // Extract best bbox
      final bbox = bboxes[0][bestIdx];
      final scaledBbox = [
        bbox[0] * imageWidth,
        bbox[1] * imageHeight,
        bbox[2] * imageWidth,
        bbox[3] * imageHeight,
      ];
      
      // Extract landmarks
      final lms = landmarks[0][bestIdx];
      final scaledLandmarks = <List<double>>[];
      for (int j = 0; j < 10; j += 2) {
        scaledLandmarks.add([
          lms[j] * imageWidth,
          lms[j + 1] * imageHeight,
        ]);
      }
      
      return {
        'bbox': scaledBbox,
        'score': bestScore,
        'landmarks': scaledLandmarks,
      };
    } catch (e) {
      print('Error parsing Format A: $e');
      return null;
    }
  }
  
  /// Parser for Format B: Anchor-based with multiple scales
  /// 
  /// Output structure:
  /// - Outputs 0-2: Bounding boxes at different scales [1, H, W, A*4]
  /// - Outputs 3-5: Confidence scores at different scales [1, H, W, A*1]
  /// - Outputs 6-8: Landmarks at different scales [1, H, W, A*10]
  /// 
  /// H, W = feature map dimensions
  /// A = number of anchors per location
  static Map<String, dynamic>? parseFormatB(
    Map<int, Object> outputs,
    int imageWidth,
    int imageHeight,
    int inputSize,
    {double confidenceThreshold = 0.5}
  ) {
    try {
      final scale = imageWidth / inputSize;
      
      double bestScore = 0.0;
      List<double>? bestBbox;
      List<List<double>>? bestLandmarks;
      
      // Feature pyramid levels (typically 3: stride 8, 16, 32)
      final numLevels = 3;
      
      for (int level = 0; level < numLevels; level++) {
        final bboxOutput = outputs[level] as List;           // [1, H, W, A*4]
        final scoreOutput = outputs[level + 3] as List;      // [1, H, W, A*1]
        final landmarkOutput = outputs[level + 6] as List;   // [1, H, W, A*10]
        
        final featureH = bboxOutput[0].length;
        final featureW = bboxOutput[0][0].length;
        final stride = inputSize / featureH;
        
        // Iterate through feature map
        for (int y = 0; y < featureH; y++) {
          for (int x = 0; x < featureW; x++) {
            // Get scores for this location
            final scores = scoreOutput[0][y][x];
            
            // Check each anchor
            final numAnchors = scores.length;
            for (int a = 0; a < numAnchors; a++) {
              final score = scores[a];
              
              if (score > bestScore && score > confidenceThreshold) {
                bestScore = score;
                
                // Decode bbox
                final bboxData = bboxOutput[0][y][x];
                final centerX = (x + 0.5) * stride;
                final centerY = (y + 0.5) * stride;
                
                // Assuming distance format: [left, top, right, bottom]
                final left = bboxData[a * 4 + 0];
                final top = bboxData[a * 4 + 1];
                final right = bboxData[a * 4 + 2];
                final bottom = bboxData[a * 4 + 3];
                
                bestBbox = [
                  (centerX - left) * scale,
                  (centerY - top) * scale,
                  (centerX + right) * scale,
                  (centerY + bottom) * scale,
                ];
                
                // Decode landmarks
                final lmData = landmarkOutput[0][y][x];
                bestLandmarks = [];
                for (int i = 0; i < 10; i += 2) {
                  bestLandmarks.add([
                    (centerX + lmData[a * 10 + i]) * scale,
                    (centerY + lmData[a * 10 + i + 1]) * scale,
                  ]);
                }
              }
            }
          }
        }
      }
      
      if (bestBbox == null) return null;
      
      return {
        'bbox': bestBbox,
        'score': bestScore,
        'landmarks': bestLandmarks,
      };
    } catch (e) {
      print('Error parsing Format B: $e');
      return null;
    }
  }
  
  /// Parser for Format C: Post-processed detections (simplest)
  /// 
  /// Output structure:
  /// - Output 0: [1, N, 15] - Combined format
  ///   Elements: [x1, y1, x2, y2, score, lm1_x, lm1_y, ..., lm5_x, lm5_y]
  /// 
  /// This is the easiest format - already decoded and NMS applied
  static Map<String, dynamic>? parseFormatC(
    Map<int, Object> outputs,
    int imageWidth,
    int imageHeight,
    int inputSize,
    {double confidenceThreshold = 0.5}
  ) {
    try {
      final detections = outputs[0] as List; // [1, N, 15]
      final scale = imageWidth / inputSize;
      
      double bestScore = 0.0;
      List<double>? bestBbox;
      List<List<double>>? bestLandmarks;
      
      final numDetections = detections[0].length;
      for (int i = 0; i < numDetections; i++) {
        final det = detections[0][i];
        final score = det[4];
        
        if (score > bestScore && score > confidenceThreshold) {
          bestScore = score;
          
          // Extract bbox
          bestBbox = [
            det[0] * scale,
            det[1] * scale,
            det[2] * scale,
            det[3] * scale,
          ];
          
          // Extract landmarks
          bestLandmarks = [];
          for (int j = 5; j < 15; j += 2) {
            bestLandmarks.add([
              det[j] * scale,
              det[j + 1] * scale,
            ]);
          }
        }
      }
      
      if (bestBbox == null) return null;
      
      return {
        'bbox': bestBbox,
        'score': bestScore,
        'landmarks': bestLandmarks,
      };
    } catch (e) {
      print('Error parsing Format C: $e');
      return null;
    }
  }
  
  /// Parser for Format D: Separate tensors per feature level (RetinaFace style)
  /// 
  /// Output structure (9 outputs total):
  /// - Outputs 0-2: Scores for 3 feature levels [1, H, W, 2]
  /// - Outputs 3-5: Bboxes for 3 feature levels [1, H, W, 4]
  /// - Outputs 6-8: Landmarks for 3 feature levels [1, H, W, 10]
  static Map<String, dynamic>? parseFormatD(
    Map<int, Object> outputs,
    int imageWidth,
    int imageHeight,
    int inputSize,
    {double confidenceThreshold = 0.5}
  ) {
    try {
      final scale = imageWidth / inputSize;
      
      double bestScore = 0.0;
      List<double>? bestBbox;
      List<List<double>>? bestLandmarks;
      
      // Three feature levels
      final strides = [8, 16, 32];
      
      for (int level = 0; level < 3; level++) {
        final scoreOutput = outputs[level] as List;        // [1, H, W, 2]
        final bboxOutput = outputs[level + 3] as List;     // [1, H, W, 4]
        final landmarkOutput = outputs[level + 6] as List; // [1, H, W, 10]
        
        final stride = strides[level];
        final featureH = scoreOutput[0].length;
        final featureW = scoreOutput[0][0].length;
        
        for (int y = 0; y < featureH; y++) {
          for (int x = 0; x < featureW; x++) {
            // Get objectness score (second channel)
            final scores = scoreOutput[0][y][x];
            final score = scores[1]; // Foreground score
            
            if (score > bestScore && score > confidenceThreshold) {
              bestScore = score;
              
              // Get anchor center
              final centerX = (x + 0.5) * stride;
              final centerY = (y + 0.5) * stride;
              
              // Decode bbox (assuming distance to edges format)
              final bbox = bboxOutput[0][y][x];
              bestBbox = [
                (centerX - bbox[0]) * scale,
                (centerY - bbox[1]) * scale,
                (centerX + bbox[2]) * scale,
                (centerY + bbox[3]) * scale,
              ];
              
              // Decode landmarks (offsets from anchor)
              final lms = landmarkOutput[0][y][x];
              bestLandmarks = [];
              for (int i = 0; i < 10; i += 2) {
                bestLandmarks.add([
                  (centerX + lms[i]) * scale,
                  (centerY + lms[i + 1]) * scale,
                ]);
              }
            }
          }
        }
      }
      
      if (bestBbox == null) return null;
      
      return {
        'bbox': bestBbox,
        'score': bestScore,
        'landmarks': bestLandmarks,
      };
    } catch (e) {
      print('Error parsing Format D: $e');
      return null;
    }
  }
  
  /// Auto-detect format and parse accordingly
  /// 
  /// This function attempts to determine the SCRFD output format
  /// and apply the appropriate parser
  static Map<String, dynamic>? autoParseDetections(
    Map<int, Object> outputs,
    int imageWidth,
    int imageHeight,
    int inputSize,
    {double confidenceThreshold = 0.5}
  ) {
    final numOutputs = outputs.length;
    
    print('Auto-detecting SCRFD format...');
    print('Number of outputs: $numOutputs');
    
    // Try to determine format based on number of outputs
    if (numOutputs == 3) {
      print('Detected Format A or C (3 outputs)');
      
      // Check shape to distinguish A from C
      final output0 = outputs[0] as List;
      if (output0[0][0].length == 15) {
        print('Using Format C parser (combined output)');
        return parseFormatC(outputs, imageWidth, imageHeight, inputSize, 
                          confidenceThreshold: confidenceThreshold);
      } else {
        print('Using Format A parser (separate outputs)');
        return parseFormatA(outputs, imageWidth, imageHeight, 
                          confidenceThreshold: confidenceThreshold);
      }
    } else if (numOutputs == 9) {
      print('Detected Format B or D (9 outputs)');
      
      // Try Format D first (more common)
      final result = parseFormatD(outputs, imageWidth, imageHeight, inputSize, 
                                 confidenceThreshold: confidenceThreshold);
      if (result != null) return result;
      
      // Fall back to Format B
      print('Format D failed, trying Format B...');
      return parseFormatB(outputs, imageWidth, imageHeight, inputSize, 
                        confidenceThreshold: confidenceThreshold);
    } else {
      print('Unknown format with $numOutputs outputs');
      print('Please inspect model outputs and implement custom parser');
      return null;
    }
  }
  
  /// Validate detection result
  static bool isValidDetection(Map<String, dynamic>? detection) {
    if (detection == null) return false;
    
    if (!detection.containsKey('bbox') || 
        !detection.containsKey('score') ||
        !detection.containsKey('landmarks')) {
      return false;
    }
    
    final bbox = detection['bbox'] as List<double>;
    final landmarks = detection['landmarks'] as List<List<double>>?;
    
    // Check bbox validity
    if (bbox.length != 4) return false;
    if (bbox[0] >= bbox[2] || bbox[1] >= bbox[3]) return false;
    
    // Check landmarks validity (should have 5 points)
    if (landmarks != null) {
      if (landmarks.length != 5) return false;
      for (var point in landmarks) {
        if (point.length != 2) return false;
      }
    }
    
    return true;
  }
  
  /// Apply Non-Maximum Suppression if you have multiple detections
  static List<Map<String, dynamic>> applyNMS(
    List<Map<String, dynamic>> detections,
    {double iouThreshold = 0.4}
  ) {
    if (detections.isEmpty) return [];
    
    // Sort by score descending
    detections.sort((a, b) => 
      (b['score'] as double).compareTo(a['score'] as double)
    );
    
    final keep = <Map<String, dynamic>>[];
    final suppressed = <bool>[];
    
    for (int i = 0; i < detections.length; i++) {
      suppressed.add(false);
    }
    
    for (int i = 0; i < detections.length; i++) {
      if (suppressed[i]) continue;
      
      keep.add(detections[i]);
      final bboxA = detections[i]['bbox'] as List<double>;
      
      for (int j = i + 1; j < detections.length; j++) {
        if (suppressed[j]) continue;
        
        final bboxB = detections[j]['bbox'] as List<double>;
        final iou = _calculateIoU(bboxA, bboxB);
        
        if (iou > iouThreshold) {
          suppressed[j] = true;
        }
      }
    }
    
    return keep;
  }
  
  /// Calculate Intersection over Union for two bounding boxes
  static double _calculateIoU(List<double> boxA, List<double> boxB) {
    final x1 = math.max(boxA[0], boxB[0]);
    final y1 = math.max(boxA[1], boxB[1]);
    final x2 = math.min(boxA[2], boxB[2]);
    final y2 = math.min(boxA[3], boxB[3]);
    
    if (x2 < x1 || y2 < y1) return 0.0;
    
    final intersection = (x2 - x1) * (y2 - y1);
    final areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]);
    final areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]);
    final union = areaA + areaB - intersection;
    
    return intersection / union;
  }
}

/// Example usage:
void exampleUsage() {
  // After running SCRFD inference:
  final outputs = <int, Object>{
    // ... your model outputs
  };
  
  const imageWidth = 1920;
  const imageHeight = 1080;
  const inputSize = 640;
  
  // Auto-detect and parse
  final detection = SCRFDParsers.autoParseDetections(
    outputs,
    imageWidth,
    imageHeight,
    inputSize,
    confidenceThreshold: 0.6,
  );
  
  if (detection != null && SCRFDParsers.isValidDetection(detection)) {
    print('✓ Face detected!');
    print('Bbox: ${detection['bbox']}');
    print('Score: ${detection['score']}');
    print('Landmarks: ${detection['landmarks']}');
  } else {
    print('✗ No face detected');
  }
}