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

package com.google.ai.edge.examples.image_segmentation.view

import android.graphics.Bitmap
import android.graphics.Matrix
import androidx.camera.core.CameraSelector
import androidx.compose.foundation.Canvas
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Paint
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.withSaveLayer
import androidx.core.graphics.scale
import com.google.ai.edge.examples.image_segmentation.OverlayInfo

@Composable
fun SegmentationOverlay(
  overlayInfo: OverlayInfo,
  lensFacing: Int,
  backgroundBitmap: Bitmap,
  modifier: Modifier = Modifier,
) {
  Canvas(modifier = modifier) {
    val imageWidth: Float = size.width
    val imageHeight: Float = size.height

    val image = Bitmap.createBitmap(
      overlayInfo.pixels,
      overlayInfo.width,
      overlayInfo.height,
      Bitmap.Config.ARGB_8888,
    )
    val orientedBitmap = if (lensFacing == CameraSelector.LENS_FACING_FRONT) {
      // Create a matrix for horizontal flipping
      val matrix = Matrix().apply { preScale(-1f, 1f) }
      Bitmap.createBitmap(image, 0, 0, image.width, image.height, matrix, false).also {
        image.recycle()
      }
    } else {
      image
    }
    val scaledMaskBitmap = orientedBitmap.scale(imageWidth.toInt(), imageHeight.toInt(), true)
    val scaledBackgroundBitmap = backgroundBitmap.scale(imageWidth.toInt(), imageHeight.toInt(), true)

    val bounds = Rect(Offset.Zero, size)
    val paint = Paint()
    drawContext.canvas.withSaveLayer(bounds, paint) {
      drawImage(image = scaledMaskBitmap.asImageBitmap())
      drawImage(image = scaledBackgroundBitmap.asImageBitmap(), blendMode = BlendMode.SrcOut)
    }
    scaledMaskBitmap.recycle()
    scaledBackgroundBitmap.recycle()
  }
}
