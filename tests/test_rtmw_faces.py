"""RTMW 키포인트 -> 얼굴 박스·귀 시험(웹캠 증거사진용 detail.faces). 모델 없이 numpy·cv2 만 있으면 돈다."""

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from pair_vision.models.rtmw_features import faces_from_keypoints, webcam_from_keypoints

W, H = 400, 300


def rtmw_person(face_score=0.9, ears=(0.9, 0.9)):
    kps, scores = np.zeros((133, 2)), np.zeros(133)
    for i in range(68):  # 얼굴 68점을 (150~250, 80~180) 안에 깔아 둔다
        kps[23 + i] = (150 + (i % 10) * 100 / 9, 80 + (i // 10) * 100 / 6)
    scores[23:91] = face_score
    kps[3], kps[4] = (140, 130), (260, 130)  # COCO 왼귀 3, 오른귀 4
    scores[3], scores[4] = ears
    return kps, scores


def test_rtmw_face_box_and_ears():
    kps, scores = rtmw_person()
    (f,) = faces_from_keypoints([kps], [scores], W, H, face_threshold=0.5, yaw_scale=0.55, pitch_scale=1.0)
    # 점 범위 x 150~250(폭 100), y 80~180(높이 100) 에 10% 여백
    assert (f.x0, f.y0, f.x1, f.y1) == pytest.approx((140 / W, 70 / H, 260 / W, 190 / H))
    assert f.left_ear == pytest.approx((140 / W, 130 / H)) and f.right_ear == pytest.approx((260 / W, 130 / H))


def test_rtmw_ear_is_none_below_score_or_outside_frame():
    kps, scores = rtmw_person(ears=(0.2, 0.9))
    (f,) = faces_from_keypoints([kps], [scores], W, H, face_threshold=0.5, yaw_scale=0.55, pitch_scale=1.0)
    assert f.left_ear is None and f.right_ear is not None
    kps, scores = rtmw_person()
    kps[4] = (W + 30, 130)
    (f,) = faces_from_keypoints([kps], [scores], W, H, face_threshold=0.5, yaw_scale=0.55, pitch_scale=1.0)
    assert f.right_ear is None


def test_rtmw_only_people_with_a_face_and_webcam_features_carry_faces():
    (k1, s1), (k2, s2), (k3, s3) = rtmw_person(0.9), rtmw_person(0.12), rtmw_person(0.6)
    faces = faces_from_keypoints([k1, k2, k3], [s1, s2, s3], W, H, face_threshold=0.5, yaw_scale=0.55, pitch_scale=1.0)
    assert len(faces) == 2  # 얼굴 점수가 기준값 미만인 사람은 얼굴로 세지 않는다
    f = webcam_from_keypoints([k1, k3], [s1, s3], W, H, face_threshold=0.5, yaw_scale=0.55, pitch_scale=1.0)
    assert f.face_count == 2 and len(f.faces) == 2
    none = webcam_from_keypoints([k2], [s2], W, H, face_threshold=0.5, yaw_scale=0.55, pitch_scale=1.0)
    assert none.faces == ()


def _shrink_face(kps, cx, scale):
    """얼굴 68점을 (cx, 130) 중심으로 scale 배 줄이고 어깨(5·6)를 그 아래에 둔다. 뒷사람 흉내."""
    out = kps.copy()
    face = out[23:91]
    center = face.mean(axis=0)
    out[23:91] = (face - center) * scale + np.array([cx, 130])
    out[5], out[6] = (cx - 40 * scale, 220), (cx + 40 * scale, 220)
    return out


def test_main_person_is_the_largest_face_not_the_highest_score():
    # 응시자(가까워서 얼굴이 크다)보다 뒷사람(작은 얼굴)의 얼굴 점수가 조금 높아도 어깨는 응시자 것을 쓴다
    k_near, s_near = rtmw_person(face_score=0.95)
    k_near[5], k_near[6] = (130, 260), (270, 260)
    s_near[5] = s_near[6] = 0.9
    k_far, s_far = rtmw_person(face_score=0.99)
    k_far = _shrink_face(k_far, 340, 0.5)
    s_far[5] = s_far[6] = 0.9

    f = webcam_from_keypoints([k_far, k_near], [s_far, s_near], W, H, face_threshold=0.5, yaw_scale=0.55, pitch_scale=1.0)

    assert f.face_count == 2
    assert f.shoulders.cx == pytest.approx(200 / W)
