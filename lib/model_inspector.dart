import 'dart:io';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as img;

/// Utility class to inspect TFLite model structure and test outputs
class ModelInspector {
  
  /// Inspect a TFLite model and print its structure
  static Future<void> inspectModel(String modelPath) async {
    try {
      print('=' * 60);
      print('INSPECTING MODEL: $modelPath');
      print('=' * 60);
      
      final interpreter = await Interpreter.fromAsset(modelPath);
      
      // Input tensors
      print('\n📥 INPUT TENSORS:');
      print('-' * 60);
      final inputTensors = interpreter.getInputTensors();
      for (int i = 0; i < inputTensors.length; i++) {
        final tensor = inputTensors[i];
        print('Input $i:');
        print('  Shape: ${tensor.shape}');
        print('  Type: ${tensor.type}');
        print('  Name: ${tensor.name}');
      }
      
      // Output tensors
      print('\n📤 OUTPUT TENSORS:');
      print('-' * 60);
      final outputTensors = interpreter.getOutputTensors();
      for (int i = 0; i < outputTensors.length; i++) {
        final tensor = outputTensors[i];
        print('Output $i:');
        print('  Shape: ${tensor.shape}');
        print('  Type: ${tensor.type}');
        print('  Name: ${tensor.name}');
      }
      
      print('\n' + '=' * 60);
      print('INSPECTION COMPLETE');
      print('=' * 60);
      
      interpreter.close();
    } catch (e) {
      print('❌ Error inspecting model: $e');
    }
  }
  
  /// Test SCRFD model with a sample image and print outputs
  static Future<void> testSCRFD(String modelPath, String imagePath) async {
    try {
      print('\n' + '=' * 60);
      print('TESTING SCRFD MODEL');
      print('=' * 60);
      
      final interpreter = await Interpreter.fromAsset(modelPath);
      
      // Load and preprocess image
      print('\n🖼️  Loading image: $imagePath');
      final imageBytes = await File(imagePath).readAsBytes();
      final image = img.decodeImage(imageBytes);
      
      if (image == null) {
        print('❌ Failed to decode image');
        return;
      }
      
      print('   Original size: ${image.width}x${image.height}');
      
      // Get input shape
      final inputShape = interpreter.getInputTensor(0).shape;
      final inputSize = inputShape[1]; // Assuming square input
      print('   Model input size: ${inputSize}x${inputSize}');
      
      // Preprocess
      final input = _preprocessImage(image, inputSize);
      print('   ✓ Image preprocessed');
      
      // Prepare outputs
      final outputTensors = interpreter.getOutputTensors();
      final outputs = <int, Object>{};
      
      for (int i = 0; i < outputTensors.length; i++) {
        outputs[i] = _createOutputBuffer(outputTensors[i].shape);
      }
      
      // Run inference
      print('\n🔄 Running inference...');
      final stopwatch = Stopwatch()..start();
      interpreter.runForMultipleInputs([input], outputs);
      stopwatch.stop();
      print('   ✓ Inference complete (${stopwatch.elapsedMilliseconds}ms)');
      
      // Print output details
      print('\n📊 OUTPUT DETAILS:');
      print('-' * 60);
      
      for (int i = 0; i < outputs.length; i++) {
        print('\nOutput $i:');
        print('  Shape: ${outputTensors[i].shape}');
        
        final output = outputs[i];
        _printOutputSample(output, i);
      }
      
      print('\n' + '=' * 60);
      print('TEST COMPLETE');
      print('=' * 60);
      
      interpreter.close();
    } catch (e) {
      print('❌ Error testing model: $e');
      print('Stack trace: ${StackTrace.current}');
    }
  }
  
  /// Test MobileFaceNet model with a face image
  static Future<void> testMobileFaceNet(String modelPath, String imagePath) async {
    try {
      print('\n' + '=' * 60);
      print('TESTING MOBILEFACENET MODEL');
      print('=' * 60);
      
      final interpreter = await Interpreter.fromAsset(modelPath);
      
      // Load and preprocess image
      print('\n🖼️  Loading face image: $imagePath');
      final imageBytes = await File(imagePath).readAsBytes();
      final image = img.decodeImage(imageBytes);
      
      if (image == null) {
        print('❌ Failed to decode image');
        return;
      }
      
      print('   Original size: ${image.width}x${image.height}');
      
      // Preprocess to 112x112
      final input = _preprocessImage(image, 112);
      print('   ✓ Face resized to 112x112');
      
      // Prepare output
      final outputShape = interpreter.getOutputTensor(0).shape;
      print('   Output shape: $outputShape');
      
      final output = List.generate(
        outputShape[0],
        (_) => List.filled(outputShape[1], 0.0),
      );
      
      // Run inference
      print('\n🔄 Running inference...');
      final stopwatch = Stopwatch()..start();
      interpreter.run(input, output);
      stopwatch.stop();
      print('   ✓ Inference complete (${stopwatch.elapsedMilliseconds}ms)');
      
      // Print embedding
      final embedding = output[0];
      print('\n📊 EMBEDDING:');
      print('-' * 60);
      print('   Dimensions: ${embedding.length}');
      print('   First 10 values: ${embedding.take(10).toList()}');
      print('   Min value: ${embedding.reduce((a, b) => a < b ? a : b)}');
      print('   Max value: ${embedding.reduce((a, b) => a > b ? a : b)}');
      
      // Calculate L2 norm
      double sum = 0.0;
      for (var val in embedding) {
        sum += val * val;
      }
      final norm = sqrt(sum);
      print('   L2 norm: $norm');
      print('   (Should be ~1.0 after normalization)');
      
      print('\n' + '=' * 60);
      print('TEST COMPLETE');
      print('=' * 60);
      
      interpreter.close();
    } catch (e) {
      print('❌ Error testing model: $e');
    }
  }
  
  /// Preprocess image for model input
  static List<List<List<List<double>>>> _preprocessImage(img.Image image, int size) {
    final resized = img.copyResize(image, width: size, height: size);
    
    final input = List.generate(
      1,
      (_) => List.generate(
        size,
        (y) => List.generate(
          size,
          (x) => List.filled(3, 0.0),
        ),
      ),
    );
    
    for (int y = 0; y < size; y++) {
      for (int x = 0; x < size; x++) {
        final pixel = resized.getPixel(x, y);
        
        // Normalize to [-1, 1]
        input[0][y][x][0] = (pixel.r - 127.5) / 127.5;
        input[0][y][x][1] = (pixel.g - 127.5) / 127.5;
        input[0][y][x][2] = (pixel.b - 127.5) / 127.5;
      }
    }
    
    return input;
  }
  
  /// Create output buffer based on shape
  static Object _createOutputBuffer(List<int> shape) {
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
  
  /// Print sample of output data
  static void _printOutputSample(Object output, int outputIndex) {
    if (output is List) {
      print('  Type: List');
      print('  Length: ${output.length}');
      
      if (output.isNotEmpty) {
        print('  First element type: ${output[0].runtimeType}');
        
        // Print sample data
        if (output[0] is List) {
          final nested = output[0] as List;
          print('  First element length: ${nested.length}');
          
          if (nested.isNotEmpty) {
            if (nested[0] is List) {
              final doubleNested = nested[0] as List;
              print('  Sample data (first row): ${doubleNested.take(5).toList()}...');
            } else {
              print('  Sample data: ${nested.take(10).toList()}...');
            }
          }
        } else {
          print('  Sample data: ${output.take(10).toList()}...');
        }
        
        // Try to find non-zero values
        _findNonZeroValues(output, outputIndex);
      }
    }
  }
  
  /// Find and print non-zero values (useful for detecting where faces are)
  static void _findNonZeroValues(List output, int outputIndex) {
    int nonZeroCount = 0;
    List<double> nonZeroValues = [];
    
    void searchRecursive(dynamic data) {
      if (data is List) {
        for (var item in data) {
          searchRecursive(item);
        }
      } else if (data is num) {
        if (data.abs() > 0.01) {
          nonZeroCount++;
          if (nonZeroValues.length < 10) {
            nonZeroValues.add(data.toDouble());
          }
        }
      }
    }
    
    searchRecursive(output);
    
    print('  Non-zero values: $nonZeroCount');
    if (nonZeroValues.isNotEmpty) {
      print('  Sample non-zero: $nonZeroValues');
    }
  }
  
  /// Helper sqrt function
  static double sqrt(double value) {
    if (value < 0) return 0;
    double x = value;
    double prev;
    do {
      prev = x;
      x = (x + value / x) / 2;
    } while ((x - prev).abs() > 0.0001);
    return x;
  }
}

// Example usage:
void main() async {
  // Inspect SCRFD model structure
  await ModelInspector.inspectModel('assets/scrfd_10g_bnkps_float32.tflite');
  
  // Inspect MobileFaceNet model structure
  await ModelInspector.inspectModel('assets/mbf_float32.tflite');
  
  // Test SCRFD with a sample image
  await ModelInspector.testSCRFD(
    'assets/scrfd_10g_bnkps_float32.tflite',
    '/path/to/test/image.jpg',
  );
  
  // Test MobileFaceNet with a cropped face image
  await ModelInspector.testMobileFaceNet(
    'assets/mbf_float32.tflite',
    '/path/to/face/image.jpg',
  );
}