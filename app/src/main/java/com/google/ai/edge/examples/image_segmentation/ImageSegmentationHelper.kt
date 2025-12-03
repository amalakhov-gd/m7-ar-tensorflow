/*
 * Copyright 2025 The Google AI Edge Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.ai.edge.examples.image_segmentation

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Matrix
import android.os.SystemClock
import android.util.Log
import androidx.core.graphics.scale
import com.google.ai.edge.examples.image_segmentation.TensorUtils.logTensorStats
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import java.nio.FloatBuffer
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext

class ImageSegmentationHelper(private val context: Context) {
  /** As the result of image segmentation, this value emits map of probabilities */
  val segmentation: SharedFlow<SegmentationResult>
    get() = _segmentation

  private val _segmentation =
    MutableSharedFlow<SegmentationResult>(
      extraBufferCapacity = 64,
      onBufferOverflow = BufferOverflow.DROP_OLDEST,
    )

  val error: SharedFlow<Throwable?>
    get() = _error

  private val _error = MutableSharedFlow<Throwable?>()

  // Accessed only with singleThreadDispatcher.
  private var segmenter: Segmenter? = null
  private val singleThreadDispatcher = Dispatchers.IO.limitedParallelism(1, "ModelDispatcher")

  /** Init a CompiledModel from AI Pack. */
  suspend fun initSegmenter(acceleratorEnum: AcceleratorEnum = AcceleratorEnum.CPU) {
    cleanup()
    try {
      withContext(singleThreadDispatcher) {
        val model =
          CompiledModel.create(
            context.assets,
            "semsegm_with_metadata.tflite",
            CompiledModel.Options(toAccelerator(acceleratorEnum)),
            null,
          )
        segmenter = Segmenter(model)
        Log.d(TAG, "Created an image segmenter")
      }
    } catch (e: Exception) {
      Log.i(TAG, "Create LiteRT from selfie_multiclass is failed: ${e.message}")
      _error.emit(e)
    }
  }

  /** Cleanup resources when the helper is no longer needed */
  suspend fun cleanup() {
    try {
      withContext(singleThreadDispatcher) {
        segmenter?.cleanup()
        segmenter = null
        Log.d(TAG, "Destroyed the image segmenter")
      }
    } catch (e: Exception) {
      Log.e(TAG, "Error during cleanup: ${e.message}")
    }
  }

  suspend fun segment(bitmap: Bitmap, rotationDegrees: Int) {
    try {
      withContext(singleThreadDispatcher) {
        segmenter?.segment(bitmap, rotationDegrees)?.let { segmentationResult ->
          if (isActive) {
            _segmentation.emit(segmentationResult)
          }
        }
      }
    } catch (e: Exception) {
      Log.i(TAG, "Image segment error occurred: ${e.message}")
      _error.emit(e)
    }
  }

  private class Segmenter(
    private val model: CompiledModel,
  ) {
    private val inputBuffers = model.createInputBuffers()
    private val outputBuffers = model.createOutputBuffers()

    fun cleanup() {
      inputBuffers.forEach { it.close() }
      outputBuffers.forEach { it.close() }
      // The CompiledModel will handle the cleanup of tensor buffers
      model.close()
    }

    fun segment(bitmap: Bitmap, rotationDegrees: Int): SegmentationResult {
      val totalStartTime = SystemClock.uptimeMillis()
      val rotation = -rotationDegrees / 90
      val height = INPUT_SIZE
      val width = INPUT_SIZE

      // Preprocessing timing
      val preprocessStartTime = SystemClock.uptimeMillis()
      var image = bitmap.scale(width, height, true)
      image = rot90Clockwise(image, rotation)
      val inputFloatArray = normalize(image, MEAN, STDDEV)
      val preprocessTime = SystemClock.uptimeMillis() - preprocessStartTime
      Log.d(TAG, "Preprocessing time: $preprocessTime ms")

      // Inference timing (includes both model execution and mask processing)
      val inferenceStartTime = SystemClock.uptimeMillis()
      val segmentResult = segment(inputFloatArray)
      val inferenceTime = SystemClock.uptimeMillis() - inferenceStartTime
      Log.d(TAG, "Inference time: $inferenceTime ms")

      val totalTime = SystemClock.uptimeMillis() - totalStartTime
      Log.d(TAG, "Total segmentation time: $totalTime ms")

      return SegmentationResult(segmentResult, inferenceTime)
    }

    private fun rot90Clockwise(image: Bitmap, numRotation: Int): Bitmap {
      val effectiveRotation = numRotation % 4

      if (effectiveRotation == 0) {
        return image
      }

      val width = image.width
      val height = image.height
      val matrix = Matrix()
      matrix.postTranslate(width * -0.5f, height * -0.5f)
      matrix.postRotate(-90f * effectiveRotation)
      val newW = if (effectiveRotation % 2 == 0) width else height
      val newH = if (effectiveRotation % 2 == 0) height else width
      matrix.postTranslate(newW * 0.5f, newH * 0.5f)
      return Bitmap.createBitmap(image, 0, 0, width, height, matrix, false)
    }

    private fun normalize(image: Bitmap, mean: Float, stddev: Float): FloatArray {
      val width = image.width
      val height = image.height
      val numPixels = width * height
      val pixelsIntArray = IntArray(numPixels)
      val outputFloatArray = FloatArray(numPixels * INPUT_CHANNELS) // 3 channels (R, G, B)

      image.getPixels(pixelsIntArray, 0, width, 0, 0, width, height)

      for (i in 0 until numPixels) {
        val pixel = pixelsIntArray[i]

        // Extract channels (ARGB_8888 format assumed)
        val red = Color.red(pixel).toFloat()
        val green = Color.green(pixel).toFloat()
        val blue = Color.blue(pixel).toFloat()

        // Normalize and store in interleaved format
        val outputBaseIndex = i * INPUT_CHANNELS
        outputFloatArray[outputBaseIndex + 0] = (red - mean) / stddev // Red
        outputFloatArray[outputBaseIndex + 1] = (green - mean) / stddev // Green
        outputFloatArray[outputBaseIndex + 2] = (blue - mean) / stddev // Blue
      }

      return outputFloatArray
    }

    private fun segment(inputFloatArray: FloatArray): Segmentation {
      // MODEL EXECUTION PHASE
      val modelExecStartTime = SystemClock.uptimeMillis()

      // Write input data - measure time
      val bufferWriteStartTime = SystemClock.uptimeMillis()
      inputBuffers[0].writeFloat(inputFloatArray)
      val bufferWriteTime = SystemClock.uptimeMillis() - bufferWriteStartTime
      Log.d(TAG, "Buffer write time: $bufferWriteTime ms")

      // Optional tensor inspection
      logTensorStats("Input tensor", inputFloatArray)

      // Run model inference - measure time
      val modelRunStartTime = SystemClock.uptimeMillis()
      model.run(inputBuffers, outputBuffers)
      val modelRunTime = SystemClock.uptimeMillis() - modelRunStartTime
      Log.d(TAG, "Model.run() time: $modelRunTime ms")

      // Read output data - measure time
      val bufferReadStartTime = SystemClock.uptimeMillis()
      val outputFloatArray = outputBuffers[0].readFloat()
      val outputBuffer = FloatBuffer.wrap(outputFloatArray)
      val bufferReadTime = SystemClock.uptimeMillis() - bufferReadStartTime
      Log.d(TAG, "Buffer read time: $bufferReadTime ms")

      val modelExecTime = SystemClock.uptimeMillis() - modelExecStartTime
      Log.d(TAG, "Total model execution time: $modelExecTime ms")

      // Optional tensor inspection
      logTensorStats("Output tensor", outputFloatArray)

      // POSTPROCESSING PHASE
      val postprocessStartTime = SystemClock.uptimeMillis()

      // Process mask from model output
      val inferenceData = InferenceData(
        width = OUTPUT_SIZE,
        height = OUTPUT_SIZE,
        buffer = outputBuffer,
      )
      val mask = processImage(inferenceData)

      val postprocessTime = SystemClock.uptimeMillis() - postprocessStartTime
      Log.d(TAG, "Postprocessing time (mask creation): $postprocessTime ms")

      return Segmentation(
        listOf(Mask(mask, inferenceData.width, inferenceData.height)),
      )
    }

    private fun processImage(inferenceData: InferenceData): FloatBuffer {
      val mask = FloatBuffer.allocate(inferenceData.width * inferenceData.height)
      for (i in 0 until inferenceData.height) {
        for (j in 0 until inferenceData.width) {
          val offset = i * inferenceData.width + j
          val value = inferenceData.buffer.get(offset)
          mask.put(i * inferenceData.width + j, value)
        }
      }

      return mask
    }
  }

  data class Mask(val data: FloatBuffer, val width: Int, val height: Int)

  data class Segmentation(val masks: List<Mask>)

  enum class AcceleratorEnum {
    CPU,
    GPU,
  }

  data class SegmentationResult(val segmentation: Segmentation, val inferenceTime: Long)

  data class InferenceData(
    val width: Int,
    val height: Int,
    val buffer: FloatBuffer,
  )

  private companion object {
    const val TAG = "ImageSegmentation"
    const val INPUT_SIZE = 32
    const val INPUT_CHANNELS = 3
    private const val MEAN = 0.0f
    private const val STDDEV = 255.0f
    const val OUTPUT_SIZE = 32

    fun toAccelerator(acceleratorEnum: AcceleratorEnum): Accelerator {
      return when (acceleratorEnum) {
        AcceleratorEnum.CPU -> Accelerator.CPU
        AcceleratorEnum.GPU -> Accelerator.GPU
      }
    }
  }
}
