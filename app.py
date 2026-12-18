 import streamlit as st
import cv2
import av
import threading

from ultralytics import YOLO
from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode
)

# إعداد الصفحة
st.set_page_config(
    page_title="عداد السيارات",
    page_icon="🚗",
    layout="wide"
)

# تصميم الواجهة
st.markdown("""
<style>
.stApp {
    direction: rtl;
}
h1, h2, h3 {
    text-align: center;
}
[data-testid="stMetricValue"] {
    font-size: 30px;
    color: #00B879;
}
[data-testid="stMetricLabel"] {
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)

st.title("🚗 نظام مراقبة حركة المرور")
st.caption("تصميم عبيد الحربي")

# إنشاء بيانات التطبيق
class TrafficCounter:

    def init(self):

        self.lock = threading.Lock()
        self.model = YOLO("yolo11n.pt")

        self.line = 50
        self.confidence = 0.35

        self.reset()

    def reset(self):

        with self.lock:

            self.counted = set()
            self.previous = {}

            self.counts = {
                2: 0,
                3: 0,
                5: 0,
                7: 0
            }

            self.up = 0
            self.down = 0

    def snapshot(self):

        with self.lock:

            return (
                self.counts.copy(),
                self.up,
                self.down
            )

    def process(self, frame):

        img = frame.to_ndarray(
            format="bgr24"
        )

        h, w = img.shape[:2]

        scale = min(640 / w, 1.0)

        img = cv2.resize(
            img,
            (
                int(w * scale),
                int(h * scale)
            )
        )

        h, w = img.shape[:2]

        with self.lock:

            line_y = int(
                h * self.line / 100
            )

            results = self.model.track(
                img,
                persist=True,
                classes=[2, 3, 5, 7],
                conf=self.confidence,
                tracker="bytetrack.yaml",
                imgsz=640,
                verbose=False
            )

            boxes = results[0].boxes

            if boxes.id is not None:

                for box in boxes:

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0].tolist()
                    )

                    car_id = int(
                        box.id.item()
                    )

                    cls = int(
                        box.cls.item()
                    )

                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2

                    # منطقة لمنع العد الخاطئ
                    margin = max(5, int(h * 0.02))

                    if cy < line_y - margin:
                        side = -1

                    elif cy > line_y + margin:
                        side = 1

                    else:
                        side = 0

                    old_side = self.previous.get(
                        car_id, 0
                    )

                    if (
                        side != 0
                        and old_side != 0
                        and side != old_side
                        and car_id not in self.counted
                    ):

                        self.counts[cls] += 1
                        self.counted.add(car_id)

                        if side == 1:
                            self.down += 1

                        else:
                            self.up += 1

                    if side != 0:

                        self.previous[car_id] = side

                    # لون إطار المركبة
                    color = (0, 255, 0)

                    if car_id in self.counted:
                        color = (255, 150, 0)

                    cv2.rectangle(
                        img,
                        (x1, y1),
                        (x2, y2),
                        color,
                        2
                    )
                  cv2.circle(
                        img,
                        (cx, cy),
                        4,
                        (0, 255, 255),
                        -1
                    )

                    names = {
                        2: "Car",
                        3: "Motorcycle",
                        5: "Bus",
                        7: "Truck"
                    }

                    label = (
                        f"{names[cls]} "
                        f"ID:{car_id}"
                    )

                    cv2.putText(
                        img,
                        label,
                        (x1, max(15, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        color,
                        2
                    )

            # خط العد الأحمر
            cv2.line(
                img,
                (0, line_y),
                (w, line_y),
                (0, 0, 255),
                3
            )

            total = sum(
                self.counts.values()
            )

            cv2.rectangle(
                img,
                (5, 5),
                (210, 80),
                (20, 20, 20),
                -1
            )

            cv2.putText(
                img,
                f"TOTAL: {total}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                img,
                f"UP: {self.up}",
                (15, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.putText(
                img,
                f"DOWN: {self.down}",
                (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

        return av.VideoFrame.from_ndarray(
            img,
            format="bgr24"
        )


# حفظ البيانات داخل الجلسة
if "counter" not in st.session_state:

    st.session_state.counter = TrafficCounter()

counter = st.session_state.counter

# إعدادات التحكم
with st.expander("⚙️ إعدادات الكاميرا والعد"):

    line = st.slider(
        "موقع خط العد الأحمر",
        10, 90, 50
    )

    confidence = st.slider(
        "حساسية التعرف",
        0.10, 0.90, 0.35,
        step=0.05
    )

    camera = st.selectbox(
        "اختيار الكاميرا",
        [
            "الكاميرا الخلفية",
            "الكاميرا الأمامية"
        ]
    )

    facing = (
        "environment"
        if camera == "الكاميرا الخلفية"
        else "user"
    )

    with counter.lock:

        if counter.line != line:
            counter.previous.clear()

        counter.line = line
        counter.confidence = confidence

# تشغيل كاميرا الجوال
webrtc_ctx = webrtc_streamer(

    key=f"traffic-camera-{facing}",

    mode=WebRtcMode.SENDRECV,

    video_frame_callback=counter.process,

    rtc_configuration={
        "iceServers": [
            {
                "urls": [
                    "stun:stun.l.google.com:19302"
                ]
            }
        ]
    },

    media_stream_constraints={
        "video": {
            "facingMode": {
                "ideal": facing
            },
            "width": {
                "ideal": 640
            },
            "height": {
                "ideal": 480
            },
            "frameRate": {
                "ideal": 10,
                "max": 15
            }
        },
        "audio": False
    },

    async_processing=True
)

# زر تصفير العدادات
if st.button(
    "🔄 تصفير جميع العدادات",
    use_container_width=True
):
    counter.reset()

# تحديث الإحصائيات كل ثانية
@st.fragment(run_every=1)
def show_statistics():

    counts, up, down = counter.snapshot()

    total = sum(counts.values())

    st.metric(
        "إجمالي المركبات المارة",
        total
    )

    c1, c2 = st.columns(2)
  c1.metric(
        "🚗 السيارات",
        counts[2]
    )

    c2.metric(
        "🚛 الشاحنات",
        counts[7]
    )

    c3, c4 = st.columns(2)

    c3.metric(
        "🚌 الحافلات",
        counts[5]
    )

    c4.metric(
        "🏍️ الدراجات النارية",
        counts[3]
    )

    c5, c6 = st.columns(2)

    c5.metric(
        "⬆️ الاتجاه الأول",
        up
    )

    c6.metric(
        "⬇️ الاتجاه الثاني",
        down
    )

show_statistics()

st.divider()

st.caption(
    "نظام العد الذكي للمركبات | "
    "تصميم عبيد الحربي"
)
