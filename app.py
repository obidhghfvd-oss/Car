import streamlit as st
import cv2
import av
import threading
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, WebRtcMode

st.set_page_config(page_title='عداد السيارات', page_icon='🚗', layout='centered')
st.title('🚗 عداد السيارات الذكي')
st.caption('تصميم عبيد الحربي')

class Counter:
    def __init__(self):
        self.lock = threading.Lock()
        self.model = YOLO('yolo11n.pt')
        self.line = 50
        self.conf = 0.35
        self.reset()

    def reset(self):
        with self.lock:
            self.counts = {2: 0, 3: 0, 5: 0, 7: 0}
            self.previous = {}
            self.counted = set()
            self.up = 0
            self.down = 0

    def process(self, frame):
        img = frame.to_ndarray(format='bgr24')
        h, w = img.shape[:2]
        scale = min(640 / w, 1)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
        h, w = img.shape[:2]
        with self.lock:
            y = int(h * self.line / 100)
            margin = max(5, int(h * 0.02))
            result = self.model.track(img, persist=True, classes=[2, 3, 5, 7], conf=self.conf, tracker='bytetrack.yaml', verbose=False)[0]
            if result.boxes.id is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    tid = int(box.id.item())
                    cls = int(box.cls.item())
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    side = -1 if cy < y - margin else (1 if cy > y + margin else 0)
                    old = self.previous.get(tid, 0)
                    if side and old and side != old and tid not in self.counted:
                        self.counts[cls] += 1
                        self.counted.add(tid)
                        if side == 1:
                            self.down += 1
                        else:
                            self.up += 1
                    if side:
                        self.previous[tid] = side
                    color = (255, 150, 0) if tid in self.counted else (0, 255, 0)
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    cv2.circle(img, (cx, cy), 4, color, -1)
                    cv2.putText(img, f'{self.model.names[cls]} ID:{tid}', (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            cv2.line(img, (0, y), (w, y), (0, 0, 255), 2)
            cv2.putText(img, f'TOTAL: {sum(self.counts.values())}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        return av.VideoFrame.from_ndarray(img, format='bgr24')

if 'counter' not in st.session_state:
    st.session_state.counter = Counter()
counter = st.session_state.counter

with st.expander('إعدادات الكاميرا'):
    line = st.slider('موقع خط العد', 10, 90, 50)
    conf = st.slider('عتبة الثقة', 0.10, 0.90, 0.35, 0.05)
    camera = st.selectbox('الكاميرا', ['الخلفية', 'الأمامية'])

with counter.lock:
    if counter.line != line:
        counter.previous.clear()
    counter.line = line
    counter.conf = conf

facing = 'environment' if camera == 'الخلفية' else 'user'

webrtc_streamer(
    key='traffic-' + facing,
    mode=WebRtcMode.SENDRECV,
    video_frame_callback=counter.process,
    rtc_configuration={'iceServers': [{'urls': ['stun:stun.l.google.com:19302']}]},
    media_stream_constraints={'video': {'facingMode': {'ideal': facing}, 'width': {'ideal': 640}, 'frameRate': {'ideal': 10, 'max': 15}}, 'audio': False},
    async_processing=True,
)

if st.button('تصفير العدادات', use_container_width=True):
    counter.reset()

@st.fragment(run_every=1)
def statistics():
    with counter.lock:
        counts = counter.counts.copy()
        up, down = counter.up, counter.down
    st.metric('إجمالي المركبات', sum(counts.values()))
    a, b = st.columns(2)
    a.metric('السيارات', counts[2])
    b.metric('الشاحنات', counts[7])
    a.metric('الحافلات', counts[5])
    b.metric('الدراجات النارية', counts[3])
    a.metric('الاتجاه الأول', up)
    b.metric('الاتجاه الثاني', down)

statistics()
