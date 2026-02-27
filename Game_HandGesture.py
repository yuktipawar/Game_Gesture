import cv2
import pygame
import numpy as np
import pyttsx3
import threading
import queue

# =======================
# TEXT TO SPEECH (SAFE)
# =======================
engine = pyttsx3.init()
engine.setProperty("rate", 150)

speech_queue = queue.Queue()

def tts_worker():
    while True:
        text = speech_queue.get()
        if text is None:
            break
        engine.say(text)
        engine.runAndWait()
        speech_queue.task_done()

threading.Thread(target=tts_worker, daemon=True).start()

def speak(text):
    if speech_queue.empty():
        speech_queue.put(text)

# =======================
# INIT GAME
# =======================
pygame.init()
pygame.mixer.init()

WIDTH, HEIGHT = 800, 500
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Balloon Shooter (Hand Gesture)")
clock = pygame.time.Clock()

# =======================
# LOAD SOUNDS
# =======================
hit_sound = pygame.mixer.Sound("hit.wav")
miss_sound = pygame.mixer.Sound("miss.wav")
shoot_sound = pygame.mixer.Sound("shoot.wav")

# =======================
# FONT & SCORE
# =======================
font = pygame.font.SysFont("Arial", 28)
score = 0

# =======================
# PLAYER
# =======================
player_x = WIDTH // 2
player_y = HEIGHT - 60
player_speed = 7
last_dir = None

# =======================
# BULLET
# =======================
bullet = None
bullet_speed = 14
can_shoot = True   # prevents auto fire

# =======================
# BALLOON CLASS
# =======================
class Balloon:
    def __init__(self, x, y):
        self.image = pygame.image.load("balloon.png").convert_alpha()
        self.image = pygame.transform.scale(self.image, (60, 80))
        self.rect = self.image.get_rect(center=(x, y))
        self.mask = pygame.mask.from_surface(self.image)
        self.alive = True

    def draw(self):
        if self.alive:
            screen.blit(self.image, self.rect)

    def move(self):
        if self.alive:
            self.rect.y -= 0.2   # floating effect

# =======================
# CREATE BALLOONS
# =======================
balloons = []
for row in range(3):
    for col in range(7):
        balloons.append(Balloon(120 + col * 90, 100 + row * 90))

# =======================
# CAMERA
# =======================
cap = cv2.VideoCapture(0)
bg = cv2.createBackgroundSubtractorMOG2(200, 50)

# =======================
# FINGER COUNT
# =======================
def count_fingers(cnt):
    hull = cv2.convexHull(cnt, returnPoints=False)
    if hull is None or len(hull) < 3:
        return 0

    defects = cv2.convexityDefects(cnt, hull)
    if defects is None:
        return 0

    fingers = 0
    for i in range(defects.shape[0]):
        if defects[i][0][3] > 3000:
            fingers += 1
    return fingers + 1

# =======================
# MAIN LOOP
# =======================
running = True
while running:

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    fg = bg.apply(gray)
    fg = cv2.GaussianBlur(fg, (5, 5), 0)

    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fingers = 0

    if cnts:
        cnt = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(cnt) > 6000:
            x, y, w, h = cv2.boundingRect(cnt)
            cx = x + w // 2

            # MOVE LEFT
            if cx < frame.shape[1] // 3:
                player_x -= player_speed
                if last_dir != "left":
                    speak("left")
                    last_dir = "left"

            # MOVE RIGHT
            elif cx > frame.shape[1] * 2 // 3:
                player_x += player_speed
                if last_dir != "right":
                    speak("right")
                    last_dir = "right"
            else:
                last_dir = None

            # FINGER COUNT
            fingers = count_fingers(cnt)

            # SHOOT ONLY ON 2 FINGERS (NO HOLD)
            if fingers == 2 and bullet is None and can_shoot:
                bullet = pygame.Rect(player_x + 12, player_y, 6, 18)
                shoot_sound.play()
                can_shoot = False

            if fingers != 2:
                can_shoot = True

    # =======================
    # BULLET LOGIC
    # =======================
    if bullet:
        bullet.y -= bullet_speed

        for balloon in balloons:
            if balloon.alive:
                ox = bullet.centerx - balloon.rect.x
                oy = bullet.centery - balloon.rect.y

                if 0 <= ox < balloon.rect.width and 0 <= oy < balloon.rect.height:
                    if balloon.mask.get_at((ox, oy)):
                        balloon.alive = False
                        bullet = None
                        score += 10
                        hit_sound.play()
                        speak("hit")
                        break

        if bullet and bullet.y < 0:
            bullet = None
            miss_sound.play()
            speak("missed")

    # =======================
    # DRAW
    # =======================
    screen.fill((20, 20, 20))

    for balloon in balloons:
        balloon.move()
        balloon.draw()

    pygame.draw.rect(screen, (0, 255, 0), (player_x, player_y, 30, 30))

    if bullet:
        pygame.draw.rect(screen, (255, 255, 0), bullet)

    score_text = font.render(f"Score: {score}", True, (255, 255, 255))
    screen.blit(score_text, (20, 20))

    pygame.display.update()
    cv2.imshow("Hand Control", frame)

    # QUIT WITH Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        running = False

    clock.tick(30)

# =======================
# CLEANUP
# =======================
cap.release()
cv2.destroyAllWindows()
pygame.quit()
