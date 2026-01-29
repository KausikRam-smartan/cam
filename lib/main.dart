import 'dart:io';
import 'package:flutter/material.dart';
import 'package:camera/camera.dart';
import 'camera.dart';
import 'ai_processor.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Selfie AI',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        primarySwatch: Colors.deepPurple,
        useMaterial3: true,
      ),
      home: const MyHomePage(title: 'Face Recognition AI'),
    );
  }
}

class MyHomePage extends StatefulWidget {
  const MyHomePage({super.key, required this.title});

  final String title;

  @override
  State<MyHomePage> createState() => _MyHomePageState();
}

class _MyHomePageState extends State<MyHomePage> {
  XFile? _imageFile;
  Map<String, dynamic>? _aiResult;
  bool _isProcessing = false;
  bool _isModelLoading = true;
  final aiProcessor = AIProcessor();

  @override
  void initState() {
    super.initState();
    _initAI();
  }

  Future<void> _initAI() async {
    setState(() => _isModelLoading = true);
    final success = await aiProcessor.loadModel();
    setState(() => _isModelLoading = false);
    
    if (!success && mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Failed to load AI model'),
          backgroundColor: Colors.red,
        ),
      );
    }
  }

  Future<void> _openCamera() async {
    final image = await Navigator.of(context).push<XFile>(
      MaterialPageRoute(
        builder: (context) => CameraScreen(
          onPictureTaken: (image) {
            Navigator.of(context).pop(image);
          },
        ),
      ),
    );

    if (image != null) {
      setState(() {
        _imageFile = image;
        _isProcessing = true;
        _aiResult = null;
      });

      // Run AI processing
      final result = await aiProcessor.runAI(image);

      setState(() {
        _aiResult = result;
        _isProcessing = false;
      });

      // Show result message
      if (mounted) {
        if (result['success'] == true) {
          ScaffoldMessenger.of(context).showSnackBar(
            const SnackBar(
              content: Text('Face embeddings generated successfully!'),
              backgroundColor: Colors.green,
            ),
          );
        } else {
          ScaffoldMessenger.of(context).showSnackBar(
            SnackBar(
              content: Text('Error: ${result['error']}'),
              backgroundColor: Colors.red,
            ),
          );
        }
      }
    }
  }

  void _clearImage() {
    setState(() {
      _imageFile = null;
      _aiResult = null;
    });
  }

  @override
  void dispose() {
    aiProcessor.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text(widget.title),
        backgroundColor: Theme.of(context).colorScheme.inversePrimary,
      ),
      body: _isModelLoading
          ? const Center(
              child: Column(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  CircularProgressIndicator(),
                  SizedBox(height: 16),
                  Text('Loading AI Model...'),
                ],
              ),
            )
          : Center(
              child: SingleChildScrollView(
                padding: const EdgeInsets.all(16.0),
                child: Column(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    if (_imageFile == null) ...[
                      const Icon(
                        Icons.face,
                        size: 100,
                        color: Colors.grey,
                      ),
                      const SizedBox(height: 20),
                      const Text(
                        'Take a selfie to generate face embeddings',
                        style: TextStyle(fontSize: 18, color: Colors.grey),
                        textAlign: TextAlign.center,
                      ),
                    ] else ...[
                      Container(
                        decoration: BoxDecoration(
                          borderRadius: BorderRadius.circular(12),
                          boxShadow: [
                            BoxShadow(
                              color: Colors.grey.withOpacity(0.3),
                              spreadRadius: 2,
                              blurRadius: 5,
                            ),
                          ],
                        ),
                        child: ClipRRect(
                          borderRadius: BorderRadius.circular(12),
                          child: Image.file(
                            File(_imageFile!.path),
                            height: 300,
                            fit: BoxFit.cover,
                          ),
                        ),
                      ),
                      const SizedBox(height: 20),
                      if (_isProcessing) ...[
                        const CircularProgressIndicator(),
                        const SizedBox(height: 10),
                        const Text('Generating face embeddings...'),
                      ] else if (_aiResult != null) ...[
                        Container(
                          padding: const EdgeInsets.all(16),
                          decoration: BoxDecoration(
                            color: _aiResult!['success']
                                ? Colors.green.withOpacity(0.1)
                                : Colors.red.withOpacity(0.1),
                            borderRadius: BorderRadius.circular(12),
                            border: Border.all(
                              color: _aiResult!['success']
                                  ? Colors.green
                                  : Colors.red,
                            ),
                          ),
                          child: Column(
                            children: [
                              Icon(
                                _aiResult!['success']
                                    ? Icons.check_circle
                                    : Icons.error,
                                size: 48,
                                color: _aiResult!['success']
                                    ? Colors.green
                                    : Colors.red,
                              ),
                              const SizedBox(height: 10),
                              Text(
                                _aiResult!['success']
                                    ? 'Success!'
                                    : 'Error',
                                style: TextStyle(
                                  fontSize: 20,
                                  fontWeight: FontWeight.bold,
                                  color: _aiResult!['success']
                                      ? Colors.green
                                      : Colors.red,
                                ),
                              ),
                              const SizedBox(height: 10),
                              if (_aiResult!['success']) ...[
                                Text(
                                  'Embeddings: ${_aiResult!['dimensions']} dimensions',
                                  style: const TextStyle(fontSize: 16),
                                ),
                                const SizedBox(height: 8),
                                Text(
                                  _aiResult!['message'],
                                  style: const TextStyle(fontSize: 14),
                                  textAlign: TextAlign.center,
                                ),
                                const SizedBox(height: 8),
                                Text(
                                  'First 5 values: ${(_aiResult!['embeddings'] as List).take(5).map((e) => e.toStringAsFixed(4)).join(', ')}...',
                                  style: const TextStyle(
                                    fontSize: 12,
                                    fontFamily: 'monospace',
                                  ),
                                  textAlign: TextAlign.center,
                                ),
                              ] else ...[
                                Text(
                                  _aiResult!['error'],
                                  style: const TextStyle(fontSize: 14),
                                  textAlign: TextAlign.center,
                                ),
                              ],
                            ],
                          ),
                        ),
                      ],
                      const SizedBox(height: 20),
                      Row(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: [
                          ElevatedButton.icon(
                            onPressed: _clearImage,
                            icon: const Icon(Icons.refresh),
                            label: const Text('Clear'),
                            style: ElevatedButton.styleFrom(
                              backgroundColor: Colors.grey,
                              foregroundColor: Colors.white,
                            ),
                          ),
                          const SizedBox(width: 10),
                          ElevatedButton.icon(
                            onPressed: _openCamera,
                            icon: const Icon(Icons.camera_alt),
                            label: const Text('Retake'),
                          ),
                        ],
                      ),
                    ],
                  ],
                ),
              ),
            ),
      floatingActionButton: _isModelLoading
          ? null
          : FloatingActionButton.extended(
              onPressed: _openCamera,
              icon: const Icon(Icons.camera_alt),
              label: Text(_imageFile == null ? 'Capture Selfie' : 'New Selfie'),
            ),
    );
  }
}