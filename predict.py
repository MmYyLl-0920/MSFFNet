import time
import os
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
from MSFFNet_interface import MSFFNet

if __name__ == "__main__":
    msffnet = MSFFNet()
    mode = "predict"
    count = False
    name_classes = ["background", "hanjiechu"]
    video_path = 0
    video_save_path = ""
    video_fps = 25.0
    test_interval = 100
    fps_image_path = "img/street.jpg"
    dir_origin_path = "img/"
    dir_save_path = "img_out/"

    heatmap_save_path = "heatmaps.png"

    simplify = True
    onnx_save_path = "model_data/msffnet.onnx"

    show_model_info = True

    if show_model_info:
        model_info = msffnet.get_model_info()
        print("\n" + "=" * 60)
        print("MSFFNet Model Information")
        print("=" * 60)
        print(f"Backbone: {model_info['backbone']}")
        print(f"Number of classes: {model_info['num_classes']}")
        print(f"Input shape: {model_info['input_shape']}")
        print(f"Total parameters: {model_info['total_parameters']:,}")
        print(f"Trainable parameters: {model_info['trainable_parameters']:,}")
        print("=" * 60 + "\n")

    if mode == "predict":
        while True:
            img = input('Input image filename (or type "exit" to quit): ')

            if img.lower() == 'exit':
                print("Exiting prediction mode.")
                break

            try:
                image = Image.open(img)
                original_image = image.copy()
                image = image.resize((512, 512))
            except Exception as e:
                print(f'Open Error! Try again! Error: {e}')
                continue

            print(f"Processing image: {img}")
            print(f"Original size: {original_image.size}")
            print(f"Resized size: {image.size}")

            r_image = msffnet.detect_image(image, count=count, name_classes=name_classes)
            r_image.show()

            save_option = input('Save result? (y/n): ')
            if save_option.lower() == 'y':
                save_name = input('Enter save filename (default: result.jpg): ') or 'result.jpg'
                r_image.save(save_name)
                print(f"Result saved as {save_name}")

            if hasattr(msffnet, 'visualize_fusion_heatmaps'):
                visualize_option = input('Visualize fusion heatmaps? (y/n): ')
                if visualize_option.lower() == 'y':
                    heatmap_name = input('Enter heatmap filename (default: heatmap.png): ') or 'heatmap.png'
                    msffnet.visualize_fusion_heatmaps(heatmap_name)
                    print(f"Heatmap saved as {heatmap_name}")

    elif mode == "video":
        print("Starting video detection...")

        capture = cv2.VideoCapture(video_path)
        if video_save_path != "":
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            out = cv2.VideoWriter(video_save_path, fourcc, video_fps, size)
            print(f"Video will be saved to: {video_save_path}")

        ref, frame = capture.read()
        if not ref:
            raise ValueError("未能正确读取摄像头（视频），请注意是否正确安装摄像头（是否正确填写视频路径）。")

        fps = 0.0
        frame_count = 0
        print("Press 'ESC' to exit video detection.")

        while True:
            t1 = time.time()
            ref, frame = capture.read()
            if not ref:
                print("Video ended or cannot read frame.")
                break

            frame_count += 1

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_pil = Image.fromarray(np.uint8(frame_rgb))
            result = msffnet.detect_image(frame_pil)
            result_np = np.array(result)
            result_bgr = cv2.cvtColor(result_np, cv2.COLOR_RGB2BGR)

            fps = (fps + (1. / (time.time() - t1))) / 2
            fps_text = f"FPS: {fps:.2f}"
            frame_text = f"Frame: {frame_count}"

            result_bgr = cv2.putText(result_bgr, fps_text, (10, 30),
                                     cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            result_bgr = cv2.putText(result_bgr, frame_text, (10, 70),
                                     cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            model_text = f"Model: MSFFNet-{msffnet.backbone}"
            result_bgr = cv2.putText(result_bgr, model_text, (10, 110),
                                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            cv2.imshow("MSFFNet Video Detection", result_bgr)

            if video_save_path != "":
                out.write(result_bgr)

            c = cv2.waitKey(1) & 0xff
            if c == 27:
                print("ESC pressed, exiting video detection.")
                break

        print(f"Video Detection Done! Processed {frame_count} frames.")
        capture.release()

        if video_save_path != "":
            print(f"Save processed video to the path: {video_save_path}")
            out.release()

        cv2.destroyAllWindows()

    elif mode == "fps":
        print("Testing FPS...")

        try:
            img = Image.open(fps_image_path)
            print(f"Test image: {fps_image_path}")
            print(f"Image size: {img.size}")

            _ = msffnet.detect_image(img)

            tact_time = msffnet.get_FPS(img, test_interval)

            print("\n" + "=" * 40)
            print("FPS Test Results")
            print("=" * 40)
            print(f"Inference time: {tact_time:.4f} seconds")
            print(f"FPS: {1 / tact_time:.2f}")
            print(f"Test iterations: {test_interval}")
            print("=" * 40)
        except Exception as e:
            print(f"FPS test error: {e}")

    elif mode == "dir_predict":
        print("Starting directory prediction...")
        if not os.path.exists(dir_origin_path):
            print(f"Error: Input directory '{dir_origin_path}' does not exist.")
            exit(1)

        if not os.path.exists(dir_save_path):
            os.makedirs(dir_save_path)
            print(f"Created output directory: {dir_save_path}")

        img_names = [f for f in os.listdir(dir_origin_path)
                     if f.lower().endswith(
                ('.bmp', '.dib', '.png', '.jpg', '.jpeg', '.pbm', '.pgm', '.ppm', '.tif', '.tiff'))]

        if not img_names:
            print(f"No image files found in directory: {dir_origin_path}")
            exit(1)

        print(f"Found {len(img_names)} images in {dir_origin_path}")
        print(f"Results will be saved to: {dir_save_path}")
        for img_name in tqdm(img_names, desc="Processing images"):
            try:
                image_path = os.path.join(dir_origin_path, img_name)
                image = Image.open(image_path)
                original_size = image.size
                image = image.resize((512, 512))
                r_image = msffnet.detect_image(image)
                save_path = os.path.join(dir_save_path, img_name)
                r_image.save(save_path)

            except Exception as e:
                print(f"\nError processing {img_name}: {e}")
                continue

        print(f"\nDirectory prediction completed!")
        print(f"Processed {len(img_names)} images.")
        print(f"Results saved to: {dir_save_path}")

    elif mode == "visualize":
        print("Generating fusion heatmaps...")

        if hasattr(msffnet, 'visualize_fusion_heatmaps'):
            msffnet.visualize_fusion_heatmaps(heatmap_save_path)
            print(f"Fusion heatmaps saved to: {heatmap_save_path}")
        else:
            print("Error: Model does not support visualization.")
            print("Please ensure the model was created with enable_visualization=True")

    elif mode == "export_onnx":
        print("Exporting model to ONNX format...")
        try:
            msffnet.convert_to_onnx(simplify, onnx_save_path)
            print(f"Model exported to ONNX format: {onnx_save_path}")
            import onnx
            model_onnx = onnx.load(onnx_save_path)
            print(f"ONNX model input shape: {model_onnx.graph.input[0].type.tensor_type.shape}")
            print(f"ONNX model output shape: {model_onnx.graph.output[0].type.tensor_type.shape}")

        except Exception as e:
            print(f"Error exporting to ONNX: {e}")
            print("Please ensure you have onnx and onnx-simplifier installed:")
            print("pip install onnx onnx-simplifier")

    else:
        raise AssertionError(
            "Please specify the correct mode: 'predict', 'video', 'fps', 'dir_predict', 'visualize' or 'export_onnx'.")