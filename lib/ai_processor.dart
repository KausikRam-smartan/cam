import 'dart:io';
import 'dart:typed_data';
import 'package:camera/camera.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as img;
import 'dart:math' as math;

class AIProcessor {
  Interpreter? _detectorInterpreter;  // SCRFD for face detection
  Interpreter? _recognizerInterpreter; // MobileFaceNet for face recognition
  bool _isModelLoaded = false;

  // SCRFD configuration
  static const int detectorInputSize = 640; // SCRFD typical input size
  
  // MobileFaceNet configuration
  static const int recognizerInputSize = 112;
  static const int embeddingDimension = 512;

  bool get isModelLoaded => _isModelLoaded;
  double _sigmoid(double x) => 1 / (1 + math.exp(-x));

  /// Load both TFLite models from assets
  Future<bool> loadModel() async {
    try {
      print('Loading models...');
      
      // Load SCRFD detector model
      _detectorInterpreter = await Interpreter.fromAsset(
        'assets/scrfd_10g_bnkps_float32.tflite'
      );
      
      // Load MobileFaceNet recognizer model
      _recognizerInterpreter = await Interpreter.fromAsset(
        'assets/mbf_float32.tflite'
      );
      
      // Print model details for debugging
      print('SCRFD Detector loaded successfully');
      print('Detector Input shape: ${_detectorInterpreter!.getInputTensor(0).shape}');
      print('Detector has ${_detectorInterpreter!.getOutputTensors().length} outputs');
      
      print('\nMobileFaceNet Recognizer loaded successfully');
      print('Recognizer Input shape: ${_recognizerInterpreter!.getInputTensor(0).shape}');
      print('Recognizer Output shape: ${_recognizerInterpreter!.getOutputTensor(0).shape}');
      
      _isModelLoaded = true;
      return true;
    } catch (e) {
      print('Error loading models: $e');
      _isModelLoaded = false;
      return false;
    }
  }

  List<List<double>> _generateCenters(int h, int w, int stride, int numAnchors) {
    final centers = <List<double>>[];
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        // For models with multiple anchors per position
        for (int a = 0; a < numAnchors; a++) {
          centers.add([x * stride.toDouble(), y * stride.toDouble()]);
        }
      }
    }
    return centers;
  }

  List<double> _decodeBBox(List<double> c, List<double> d) {
    return [
      c[0] - d[0],
      c[1] - d[1],
      c[0] + d[2],
      c[1] + d[3],
    ];
  }


  List<List<double>> _decodeKps(List<double> c, List<double> d) {
    return [
      [c[0] + d[0], c[1] + d[1]],
      [c[0] + d[2], c[1] + d[3]],
      [c[0] + d[4], c[1] + d[5]],
      [c[0] + d[6], c[1] + d[7]],
      [c[0] + d[8], c[1] + d[9]],
    ];
  }

  List<int> _nms(List<List<double>> dets, double thresh) {
    final x1 = dets.map((d) => d[0]).toList();
    final y1 = dets.map((d) => d[1]).toList();
    final x2 = dets.map((d) => d[2]).toList();
    final y2 = dets.map((d) => d[3]).toList();
    final scores = dets.map((d) => d[4]).toList();

    final areas = List.generate(
      dets.length,
      (i) => (x2[i] - x1[i] + 1) * (y2[i] - y1[i] + 1),
    );

    final order = List<int>.generate(dets.length, (i) => i)
      ..sort((a, b) => scores[b].compareTo(scores[a]));

    final keep = <int>[];

    while (order.isNotEmpty) {
      final i = order.removeAt(0);
      keep.add(i);

      order.removeWhere((j) {
        final xx1 = math.max(x1[i], x1[j]);
        final yy1 = math.max(y1[i], y1[j]);
        final xx2 = math.min(x2[i], x2[j]);
        final yy2 = math.min(y2[i], y2[j]);

        final w = math.max(0, xx2 - xx1 + 1);
        final h = math.max(0, yy2 - yy1 + 1);
        final inter = w * h;
        final ovr = inter / (areas[i] + areas[j] - inter);

        return ovr > thresh;
      });
    }
    return keep;
  }



  /// Process image: detect face with SCRFD, then generate embeddings with MobileFaceNet
  Future<Map<String, dynamic>> runAI(XFile imageFile) async {
    if (!_isModelLoaded || _detectorInterpreter == null || _recognizerInterpreter == null) {
      return {
        'success': false,
        'error': 'Models not loaded',
        'embeddings': null,
      };
    }

    try {
      print('Processing image: ${imageFile.path}');

      // Read and decode image
      final imageBytes = await File(imageFile.path).readAsBytes();
      img.Image? image = img.decodeImage(imageBytes);
      
      if (image == null) {
        return {
          'success': false,
          'error': 'Failed to decode image',
          'embeddings': null,
        };
      }

      // Step 1: Detect face using SCRFD
      print('Step 1: Detecting face with SCRFD...');
      final detectionResult = await _detectFace(image);
      
      if (!detectionResult['success']) {
        return {
          'success': false,
          'error': detectionResult['error'] ?? 'Face detection failed',
          'embeddings': null,
        };
      }

      final Map<String, dynamic> faceData = detectionResult['face'];
      final List<double> bbox = faceData['bbox'];
      final List<List<double>>? landmarks = faceData['landmarks'];

      // Step 2: Crop and align face
      print('Step 2: Cropping and aligning face...');
      img.Image croppedFace;
      
      croppedFace = _cropFace(image, bbox);

      // Step 3: Generate embeddings using MobileFaceNet
      print('Step 3: Generating embeddings with MobileFaceNet...');
      final embeddings = await _generateEmbeddings(croppedFace);

      if (embeddings == null) {
        return {
          'success': false,
          'error': 'Failed to generate embeddings',
          'embeddings': null,
        };
      }

      print('Embeddings generated successfully: ${embeddings.length} dimensions');
      print('First 5 values: ${embeddings.take(5).toList()}');

      return {
        'success': true,
        'embeddings': embeddings,
        'dimensions': embeddings.length,
        'bbox': bbox,
        'landmarks': landmarks,
        'message': 'Face embeddings generated successfully',
      };
    } catch (e) {
      print('Error during processing: $e');
      return {
        'success': false,
        'error': e.toString(),
        'embeddings': null,
      };
    }
  }

  /// Detect face using SCRFD model
  Future<Map<String, dynamic>> _detectFace(img.Image image) async {
    try {
      // 1️⃣ Preprocess and get scale factor
      final (input, detScale) = _preprocessForSCRFD(image);

      // 2️⃣ Prepare outputs
      final outputTensors = _detectorInterpreter!.getOutputTensors();
      final numOutputs = outputTensors.length;
      print('Number of output tensors: $numOutputs');
      
      // Print all output shapes for debugging
      for (int i = 0; i < numOutputs; i++) {
        print('Output $i shape: ${outputTensors[i].shape}');
      }
      
      final outputs = <int, Object>{};
      for (int i = 0; i < numOutputs; i++) {
        outputs[i] = _createOutputBuffer(outputTensors[i].shape);
      }

      // 3️⃣ Run inference
      _detectorInterpreter!.runForMultipleInputs([input], outputs);

      // Debug: Print actual output structure in detail
      print('\n=== OUTPUT STRUCTURE DEBUG ===');
      for (var key in outputs.keys) {
        final output = outputs[key];
        print('Output $key:');
        if (output is List) {
          print('  Type: List, Length: ${output.length}');
          if (output.isNotEmpty) {
            print('  First element type: ${output[0].runtimeType}');
            if (output[0] is List) {
              final inner = output[0] as List;
              print('  First element length: ${inner.length}');
              if (inner.isNotEmpty) {
                print('  Second level type: ${inner[0].runtimeType}');
                if (inner[0] is List) {
                  print('  Second level length: ${(inner[0] as List).length}');
                }
              }
            }
          }
        }
      }
      print('=== END OUTPUT DEBUG ===\n');

      // 4️⃣ Determine model configuration based on outputs
      // SCRFD outputs: [scores_stride8, scores_stride16, scores_stride32, 
      //                 bbox_stride8, bbox_stride16, bbox_stride32,
      //                 kps_stride8, kps_stride16, kps_stride32]
      int fmc; // feature map count
      List<int> strides;
      bool useKps = false;
      int numAnchors = 1; // anchors per position
      
      if (numOutputs == 6) {
        fmc = 3;
        strides = [8, 16, 32];
        useKps = false;
        numAnchors = 2; // This model has 2 anchors per position
      } else if (numOutputs == 9) {
        fmc = 3;
        strides = [8, 16, 32];
        useKps = true;
        numAnchors = 2; // This model has 2 anchors per position
      } else if (numOutputs == 10) {
        fmc = 5;
        strides = [8, 16, 32, 64, 128];
        useKps = false;
        numAnchors = 1;
      } else if (numOutputs == 15) {
        fmc = 5;
        strides = [8, 16, 32, 64, 128];
        useKps = true;
        numAnchors = 1;
      } else {
        return {
          'success': false,
          'error': 'Unsupported SCRFD model with $numOutputs outputs'
        };
      }

      print('Model config: fmc=$fmc, useKps=$useKps, strides=$strides, numAnchors=$numAnchors');
      print('Detection scale: $detScale');

      // 5️⃣ Process outputs from each stride level
      final allDetections = <List<double>>[];
      final allLandmarks = <List<List<double>>>[];

      for (int idx = 0; idx < fmc; idx++) {
        final stride = strides[idx];
        final scoreMap = outputs[idx] as List;
        final bboxMap = outputs[idx + fmc] as List;
        
        // Get feature map dimensions
        final fmHeight = detectorInputSize ~/ stride;
        final fmWidth = detectorInputSize ~/ stride;
        
        // Generate anchor centers for this stride
        final anchorCenters = _generateCenters(fmHeight, fmWidth, stride, numAnchors);
        
        // Flatten score and bbox outputs
        final scores = _flattenOutput(scoreMap);
        final bboxes = _flattenOutput(bboxMap);
        
        List<dynamic>? kpsFlat;
        if (useKps) {
          final kpsMap = outputs[idx + fmc * 2] as List;
          kpsFlat = _flattenOutput(kpsMap);
        }

        print('Stride $stride: ${anchorCenters.length} anchors, ${scores.length} scores, ${bboxes.length} bbox values');

        // Debug: Show score statistics
        final allScores = scores.map((s) => s.toDouble()).toList();
        allScores.sort();
        print('  Scores - min: ${allScores.first.toStringAsFixed(4)}, max: ${allScores.last.toStringAsFixed(4)}');
        print('  Scores > 0.5: ${allScores.where((s) => s > 0.5).length}');
        print('  Scores > 0.3: ${allScores.where((s) => s > 0.3).length}');

        // Calculate expected number of values
        final numAnchorsExpected = anchorCenters.length;
        final expectedBboxValues = numAnchorsExpected * 4;
        final expectedKpsValues = numAnchorsExpected * 10;

        // Validate output sizes
        if (scores.length != numAnchorsExpected) {
          print('Warning: Score count mismatch at stride $stride. Expected $numAnchorsExpected, got ${scores.length}');
          continue;
        }
        if (bboxes.length != expectedBboxValues) {
          print('Warning: BBox count mismatch at stride $stride. Expected $expectedBboxValues, got ${bboxes.length}');
          continue;
        }
        if (useKps && kpsFlat != null && kpsFlat.length != expectedKpsValues) {
          print('Warning: Keypoint count mismatch at stride $stride. Expected $expectedKpsValues, got ${kpsFlat.length}');
          continue;
        }

        // Process each anchor
        for (int i = 0; i < anchorCenters.length; i++) {
          // Scores should already be probabilities from the model
          final score = scores[i].toDouble();
          
          if (i < 5) {
            print('  Anchor $i: score = ${score.toStringAsFixed(4)}');
          }
          
          // Lower threshold for debugging
          if (score < 0.3) continue;

          // Decode bbox using anchor center and distance predictions
          final anchorCenter = anchorCenters[i];
          final bboxDist = <double>[
            bboxes[i * 4 + 0].toDouble() * stride,
            bboxes[i * 4 + 1].toDouble() * stride,
            bboxes[i * 4 + 2].toDouble() * stride,
            bboxes[i * 4 + 3].toDouble() * stride,
          ];
          
          final decodedBbox = _decodeBBox(anchorCenter, bboxDist);
          
          // Scale back to original image coordinates
          final bbox = [
            decodedBbox[0] / detScale,
            decodedBbox[1] / detScale,
            decodedBbox[2] / detScale,
            decodedBbox[3] / detScale,
          ];

          allDetections.add([...bbox, score]);

          // Decode keypoints if available
          if (useKps && kpsFlat != null) {
            final kpsDist = <double>[
              kpsFlat[i * 10 + 0].toDouble() * stride,
              kpsFlat[i * 10 + 1].toDouble() * stride,
              kpsFlat[i * 10 + 2].toDouble() * stride,
              kpsFlat[i * 10 + 3].toDouble() * stride,
              kpsFlat[i * 10 + 4].toDouble() * stride,
              kpsFlat[i * 10 + 5].toDouble() * stride,
              kpsFlat[i * 10 + 6].toDouble() * stride,
              kpsFlat[i * 10 + 7].toDouble() * stride,
              kpsFlat[i * 10 + 8].toDouble() * stride,
              kpsFlat[i * 10 + 9].toDouble() * stride,
            ];
            
            final decodedKps = _decodeKps(anchorCenter, kpsDist);
            
            // Scale back to original image coordinates
            final landmarks = decodedKps.map((kp) => [
              kp[0] / detScale,
              kp[1] / detScale,
            ]).toList();
            
            allLandmarks.add(landmarks);
          }
        }
      }

      print('Total detections before NMS: ${allDetections.length}');

      if (allDetections.isEmpty) {
        return {'success': false, 'error': 'No face detected'};
      }

      // 6️⃣ Apply NMS
      final keep = _nms(allDetections, 0.4);
      final best = keep.first;

      return {
        'success': true,
        'face': {
          'bbox': allDetections[best].sublist(0, 4),
          'score': allDetections[best][4],
          'landmarks': useKps && allLandmarks.isNotEmpty ? allLandmarks[best] : null,
        }
      };
    } catch (e, stackTrace) {
      print('SCRFD detection error: $e');
      print('Stack trace: $stackTrace');
      return {
        'success': false,
        'error': e.toString(),
      };
    }
  }

  /// Flatten nested list output from model
  List<dynamic> _flattenOutput(List output) {
    final flattened = <dynamic>[];
    void flatten(dynamic item) {
      if (item is List) {
        for (var element in item) {
          flatten(element);
        }
      } else {
        flattened.add(item);
      }
    }
    flatten(output);
    return flattened;
  }


  /// Preprocess image for SCRFD input with aspect ratio preservation
  /// Returns [input_tensor, scale_factor]
  (List<List<List<List<double>>>>, double) _preprocessForSCRFD(img.Image image) {
    // Calculate resize dimensions maintaining aspect ratio
    final imRatio = image.height / image.width;
    final modelRatio = detectorInputSize / detectorInputSize; // 1.0 for square input
    
    int newWidth, newHeight;
    if (imRatio > modelRatio) {
      newHeight = detectorInputSize;
      newWidth = (newHeight / imRatio).round();
    } else {
      newWidth = detectorInputSize;
      newHeight = (newWidth * imRatio).round();
    }
    
    final detScale = newHeight / image.height;
    
    // Resize maintaining aspect ratio
    final resized = img.copyResize(
      image,
      width: newWidth,
      height: newHeight,
    );

    // Create padded input (black padding)
    final input = List.generate(
      1,
      (_) => List.generate(
        detectorInputSize,
        (y) => List.generate(
          detectorInputSize,
          (x) => List.filled(3, 0.0),
        ),
      ),
    );

    // Copy resized image into padded input
    for (int y = 0; y < newHeight; y++) {
      for (int x = 0; x < newWidth; x++) {
        final p = resized.getPixel(x, y);
        input[0][y][x][0] = (p.r - 127.5) / 128.0;
        input[0][y][x][1] = (p.g - 127.5) / 128.0;
        input[0][y][x][2] = (p.b - 127.5) / 128.0;
      }
    }
    
    return (input, detScale);
  }


  /// Create output buffer based on tensor shape
  Object _createOutputBuffer(List<int> shape) {
    if (shape.length == 2) {
      return List.generate(shape[0], (_) => List.filled(shape[1], 0.0));
    } else if (shape.length == 3) {
      return List.generate(
        shape[0],
        (_) => List.generate(shape[1], (_) => List.filled(shape[2], 0.0)),
      );
    } else if (shape.length == 4) {
      return List.generate(
        shape[0],
        (_) => List.generate(
          shape[1],
          (_) => List.generate(shape[2], (_) => List.filled(shape[3], 0.0)),
        ),
      );
    }
    throw Exception('Unsupported tensor shape: $shape');
  }

  /// Crop face from image using bounding box
  img.Image _cropFace(img.Image image, List<double> bbox) {
    final x = bbox[0].toInt().clamp(0, image.width - 1);
    final y = bbox[1].toInt().clamp(0, image.height - 1);
    final width = (bbox[2] - bbox[0]).toInt().clamp(1, image.width - x);
    final height = (bbox[3] - bbox[1]).toInt().clamp(1, image.height - y);

    return img.copyCrop(image, x: x, y: y, width: width, height: height);
  }

  /// Align face using facial landmarks (eyes, nose, mouth)
  img.Image _alignFace(img.Image image, List<List<double>> landmarks) {
    // landmarks: [[x1,y1], [x2,y2], [x3,y3], [x4,y4], [x5,y5]]
    // Typically: left_eye, right_eye, nose, left_mouth, right_mouth
    
    if (landmarks.length < 2) {
      // Not enough landmarks, fall back to bbox crop
      final bbox = _getBboxFromLandmarks(landmarks, image.width, image.height);
      return _cropFace(image, bbox);
    }

    final leftEye = landmarks[0];
    final rightEye = landmarks[1];

    // Calculate angle between eyes
    final dx = rightEye[0] - leftEye[0];
    final dy = rightEye[1] - leftEye[1];
    final angle = math.atan2(dy, dx) * 180 / math.pi;

    // Rotate image to align eyes horizontally
    final rotated = img.copyRotate(image, angle: -angle);

    // Calculate center point between eyes
    final centerX = ((leftEye[0] + rightEye[0]) / 2).toInt();
    final centerY = ((leftEye[1] + rightEye[1]) / 2).toInt();

    // Crop around face center with some padding
    final faceSize = (math.sqrt(dx * dx + dy * dy) * 3).toInt();
    final x = (centerX - faceSize ~/ 2).clamp(0, rotated.width - faceSize);
    final y = (centerY - faceSize ~/ 2).clamp(0, rotated.height - faceSize);

    return img.copyCrop(
      rotated,
      x: x,
      y: y,
      width: faceSize,
      height: faceSize,
    );
  }

  /// Get bounding box from landmarks
  List<double> _getBboxFromLandmarks(
    List<List<double>> landmarks,
    int imageWidth,
    int imageHeight,
  ) {
    double minX = imageWidth.toDouble();
    double minY = imageHeight.toDouble();
    double maxX = 0.0;
    double maxY = 0.0;

    for (final point in landmarks) {
      minX = math.min(minX, point[0]);
      minY = math.min(minY, point[1]);
      maxX = math.max(maxX, point[0]);
      maxY = math.max(maxY, point[1]);
    }

    // Add padding (20%)
    final width = maxX - minX;
    final height = maxY - minY;
    final padding = math.max(width, height) * 0.2;

    return [
      (minX - padding).clamp(0, imageWidth.toDouble()),
      (minY - padding).clamp(0, imageHeight.toDouble()),
      (maxX + padding).clamp(0, imageWidth.toDouble()),
      (maxY + padding).clamp(0, imageHeight.toDouble()),
    ];
  }

  /// Generate embeddings using MobileFaceNet
  Future<List<double>?> _generateEmbeddings(img.Image croppedFace) async {
    try {
      // Preprocess for MobileFaceNet
      final input = _preprocessForMobileFaceNet(croppedFace);

      // Prepare output buffer
      final output = List.generate(1, (_) => List.filled(embeddingDimension, 0.0));

      // Run inference
      _recognizerInterpreter!.run(input, output);

      // Extract and normalize embeddings
      List<double> embeddings = List<double>.from(output[0]);
      embeddings = _normalizeEmbeddings(embeddings);

      return embeddings;
    } catch (e) {
      print('Error generating embeddings: $e');
      return null;
    }
  }

  /// Preprocess image for MobileFaceNet input (112x112)
  List<List<List<List<double>>>> _preprocessForMobileFaceNet(img.Image image) {
    final resized = img.copyResize(
      image,
      width: recognizerInputSize,
      height: recognizerInputSize,
    );

    final input = List.generate(
      1,
      (_) => List.generate(
        recognizerInputSize,
        (y) => List.generate(
          recognizerInputSize,
          (x) => List.filled(3, 0.0),
        ),
      ),
    );

    for (int y = 0; y < recognizerInputSize; y++) {
      for (int x = 0; x < recognizerInputSize; x++) {
        final pixel = resized.getPixel(x, y);

        // MobileFaceNet preprocessing: normalize to [-1, 1]
        input[0][y][x][0] = (pixel.r - 127.5) / 127.5;
        input[0][y][x][1] = (pixel.g - 127.5) / 127.5;
        input[0][y][x][2] = (pixel.b - 127.5) / 127.5;
      }
    }

    return input;
  }

  /// L2 normalize embeddings
  List<double> _normalizeEmbeddings(List<double> embeddings) {
    double sum = 0.0;
    for (var value in embeddings) {
      sum += value * value;
    }
    double norm = math.sqrt(sum);
    
    if (norm == 0) return embeddings;
    
    return embeddings.map((e) => e / norm).toList();
  }

  /// Calculate cosine similarity between two embeddings
  double cosineSimilarity(List<double> embedding1, List<double> embedding2) {
    if (embedding1.length != embedding2.length) {
      throw ArgumentError('Embeddings must have the same length');
    }

    // For normalized embeddings, cosine similarity = dot product
    double dotProduct = 0.0;
    for (int i = 0; i < embedding1.length; i++) {
      dotProduct += embedding1[i] * embedding2[i];
    }

    return dotProduct;
  }

  /// Compare two faces and return similarity score
  Future<double> compareFaces(XFile image1, XFile image2) async {
    final result1 = await runAI(image1);
    final result2 = await runAI(image2);

    if (!result1['success'] || !result2['success']) {
      throw Exception('Failed to process one or both images');
    }

    final embeddings1 = result1['embeddings'] as List<double>;
    final embeddings2 = result2['embeddings'] as List<double>;

    return cosineSimilarity(embeddings1, embeddings2);
  }

  /// Dispose the interpreters
  void dispose() {
    _detectorInterpreter?.close();
    _recognizerInterpreter?.close();
    _detectorInterpreter = null;
    _recognizerInterpreter = null;
    _isModelLoaded = false;
  }
}