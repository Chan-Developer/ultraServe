from fastapi import FastAPI, File, UploadFile, HTTPException, WebSocket
from fastapi.responses import Response
import uvicorn
import shutil
import os
import tempfile
from fastapi.responses import StreamingResponse
import cv2
import numpy as np
from typing import Generator, Dict, Any
import asyncio

from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 在生产环境中应该设置具体的域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 确保目录存在
os.makedirs("./uploads", exist_ok=True)
os.makedirs("./video_output", exist_ok=True)

model = YOLO(model='models/yolo11n.pt')

# 存储活跃的WebSocket连接
active_connections: Dict[str, WebSocket] = {}

def process_image(file_path: str) -> bytes:
    results = model.predict(source=file_path, save=False)
    if not results:
        raise ValueError('No results returned from model')
    processed_img = results[0].plot()
    ret, buf = cv2.imencode('.jpg', processed_img)
    if not ret:
        raise ValueError('Failed to encode image')
    return buf.tobytes()

# 处理视频
def process_video(file_path: str) -> str:
    # 获取视频捕捉对象
    cap = cv2.VideoCapture(file_path)

    if not cap.isOpened():
        raise ValueError('Unable to open video file')

    # 获取视频的帧率和尺寸
    fps = cap.get(cv2.CAP_PROP_FPS)
    print("fps:", fps)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 创建输出文件路径
    tmp_output_path = f"./video_output/output_video_{os.getpid()}_{id(file_path)}.mp4"
    
    # 无论是 Windows 还是 Linux，都使用 H.264 编码
    if os.name == 'nt':  # Windows系统
        fourcc = cv2.VideoWriter_fourcc(*'H264')
        out = cv2.VideoWriter(tmp_output_path, fourcc, fps, (width, height))
        if not out.isOpened():
            raise Exception("H264 codec not available")
    else:  # Linux系统
        fourcc = cv2.VideoWriter_fourcc(*'avc1')  # H.264编码
        out = cv2.VideoWriter(tmp_output_path, fourcc, fps, (width, height))
    
    while cap.isOpened():
        ret, frame = cap.read() # 逐帧处理视频
        if not ret:
            break
        # 对每一帧进行 YOLO 处理
        results = model.predict(source=frame, save=False)
        if results:
            processed_frame = results[0].plot()  # 获取检测后的帧
            out.write(processed_frame)  # 将处理后的帧写入视频

    # 确保正确释放资源
    cap.release()
    out.release()
    cv2.destroyAllWindows()  # 关闭所有OpenCV窗口

    # 返回处理后的视频文件路径
    return tmp_output_path

@app.post('/detect')
async def detect(file: UploadFile = File(...)):
    content_type = file.content_type
    if not (content_type.startswith('image/') or content_type.startswith('video/')):
        raise HTTPException(status_code=400, detail='不支持的文件类型. 请上传图片或视频.')

    suffix = os.path.splitext(file.filename)[1]
    tmp_path = None # 临时文件路径
    processed_video_path = None # 处理后的视频路径
    
    # 创建临时文件，并赋值给tmp
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        try:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name
        finally:
            file.file.close()
            print("tmp_path:", tmp_path)

        if content_type.startswith('image/'):
            print("处理图片")
            processed_bytes = process_image(tmp_path)
            return Response(content=processed_bytes, media_type='image/jpeg')
        else:
            print("处理视频")
            processed_video_path = process_video(tmp_path)
                
            # 确定正确的媒体类型
            media_type = "video/mp4"

            headers = {
                'Content-Disposition': f'attachment; filename="{file.filename}"',
                'Content-Type': 'video/mp4',
                'Access-Control-Expose-Headers': 'Content-Disposition'
            }
                
            # 使用StreamingResponse直接返回文件流
            def iterfile():
                with open(processed_video_path, "rb") as video_file:
                    yield from video_file
                    
            return StreamingResponse(iterfile(), media_type=media_type, headers=headers)

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    try:
        # 接收客户端发送的视频帧
        while True:
            # 接收二进制数据（视频帧）
            data = await websocket.receive_bytes()
            
            # 将二进制数据转换为numpy数组
            nparr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if frame is None:
                continue
            
            # 对帧进行YOLO处理
            results = model.predict(source=frame, save=False)
            if results:
                processed_frame = results[0].plot()
                
                # 将处理后的帧编码并发送回客户端
                _, buffer = cv2.imencode('.jpg', processed_frame)
                await websocket.send_bytes(buffer.tobytes())
    except Exception as e:
        print(f"WebSocket错误: {e}")
    finally:
        await websocket.close()

@app.post('/upload')
async def upload_video(file: UploadFile = File(...)):
    # 保存视频文件到服务器临时目录
    file_path = f"./uploads/{file.filename}"
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    # 返回任务信息，前端后续建立websocket时可传递文件名或任务ID
    return {"file_path": file_path}

@app.websocket("/video-stream/{client_id}")
async def video_stream(websocket: WebSocket, client_id: str):
    await websocket.accept()
    active_connections[client_id] = websocket
    
    try:
        # 等待接收文件路径
        data = await websocket.receive_json()
        file_path = data.get('file_path')
        
        if not file_path or not os.path.exists(file_path):
            await websocket.send_json({"error": "文件不存在"})
            return
        
        cap = cv2.VideoCapture(file_path)
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            # 调用YOLO检测
            results = model.predict(source=frame, save=False)
            if results:
                # 取第一个检测结果并绘制检测框
                processed_frame = results[0].plot()
                # 编码为JPEG
                success, buffer = cv2.imencode('.jpg', processed_frame)
                if success:
                    # 以二进制形式发送给前端
                    await websocket.send_bytes(buffer.tobytes())
            
            # 控制帧率
            await asyncio.sleep(0.033)  # 约30 FPS
            
        cap.release()
        await websocket.send_json({"message": "视频处理完成"})
        
    except Exception as e:
        print(f"WebSocket错误: {e}")
    finally:
        if client_id in active_connections:
            del active_connections[client_id]
        await websocket.close()

if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8000)