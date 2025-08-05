import sys
import cv2
import numpy as np
import psycopg2
from psycopg2 import pool
import face_recognition
import pickle
from PyQt5 import uic
from PyQt5.QtWidgets import QMainWindow, QPushButton, QLabel, QLineEdit,QComboBox, QMessageBox, QApplication, QDateEdit
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import QTimer
from datetime import date
from PyQt5.QtCore import QByteArray


try:
    db_pool = pool.SimpleConnectionPool(
        1, 10,  # Minimum and maximum connections
        host="localhost",
        port="5432",
        database="ITHC",
        user="postgres",
        password="admin"
    )
    if db_pool:
        print("Connection pool created successfully.")
except Exception as e:
    print(f"Error creating connection pool: {e}")

class LoginUI(QMainWindow):
    def __init__(self):
        super().__init__()
        uic.loadUi("Admin login.ui", self)  

        self.loginscan_btn = self.findChild(QPushButton, "loginscan_btn")  
        self.register_btn = self.findChild(QPushButton, "register_btn") 

        self.loginscan_btn.clicked.connect(self.open_scan_face) 
        self.register_btn.clicked.connect(self.open_register) 

        self.scan_face_window = None
        self.registration_window = None  

    def open_scan_face(self):
        if not self.scan_face_window:
            self.scan_face_window = ScanFace()
        self.scan_face_window.show()
        self.hide()

    def open_register(self):
        if not self.registration_window:
            self.registration_window = RegistrationWindow()
        self.registration_window.show()
        self.hide()

class ScanFace(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Face Recognition Login")
        self.setGeometry(100, 100, 800, 600)
        
        # UI Setup
        self.camera_label = QLabel(self)
        self.camera_label.setGeometry(80, 80, 640, 480)
        
        self.scan_button = QPushButton("Scan Face to Login", self)
        self.scan_button.setGeometry(350, 570, 150, 30)
        self.scan_button.clicked.connect(self.scan_for_login)
        
        # Status label to show detection status
        self.status_label = QLabel("No face detected", self)
        self.status_label.setGeometry(80, 40, 640, 30)
        
        self.cap = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.face_locations = []
        self.processing_frame = False

        # Initialize camera
        if not self.setup_camera():
            return

        self.timer.start(30)
        self.user_info_window = None 

    def setup_camera(self):
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            QMessageBox.critical(self, "Error", "Cannot access the camera")
            return False

        # Set higher resolution for better face detection
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return True

    def update_frame(self):
        if self.processing_frame:
            return

        self.processing_frame = True
        ret, frame = self.cap.read()
        if not ret:
            self.processing_frame = False
            return

        # Resize frame for display while maintaining aspect ratio
        display_frame = cv2.resize(frame, (640, 480))

        # Convert to RGB for face detection
        rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)

        # Detect faces
        self.face_locations = face_recognition.face_locations(
            rgb_frame,
            model="hog",
            number_of_times_to_upsample=1
        )

        #Update status label
        if self.face_locations:
            self.status_label.setText(f"Detected {len(self.face_locations)} face(s)")
            self.status_label.setStyleSheet("color: green")
        else:
            self.status_label.setText("No face detected")
            self.status_label.setStyleSheet("color: red")

        # Draw face rectangles
        for top, right, bottom, left in self.face_locations:
            cv2.rectangle(display_frame, (left, top), (right, bottom), (0, 255, 0), 2)

        # Convert to Qt format and display in the label
        h, w, ch = display_frame.shape
        qt_image = QImage(display_frame.data, w, h, ch * w, QImage.Format_BGR888)
        self.camera_label.setPixmap(QPixmap.fromImage(qt_image))

        self.processing_frame = False


    def scan_for_login(self):
        if not self.face_locations:
            QMessageBox.warning(self, "No Face Detected", "Please position your face in front of the camera.")
            return

        face_encodings_list = []
        for _ in range(3):  # Capture 3 frames
            ret, frame = self.cap.read()
            if not ret:
                continue

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_frame, model="hog")

            if face_locations:
                encodings = face_recognition.face_encodings(rgb_frame, face_locations)
                if encodings:
                    face_encodings_list.append(encodings[0])

        if not face_encodings_list:
            QMessageBox.warning(self, "Error", "Could not process face features clearly. Please try again.")
            return

        # Use the average encoding for better accuracy
        average_encoding = np.mean(face_encodings_list, axis=0)
        user_info = self.match_face_with_database(average_encoding)

        if user_info:
            self.show_user_info(user_info)
        else:
            QMessageBox.warning(
                self, "Not Recognized",
                "Face not recognized. Please ensure proper lighting and positioning, or register if you're a new user."
            )
            # Open "Add Profile" UI
            self.add_profile_window = QMainWindow()  # Create a new window
            uic.loadUi("Add Profile.ui", self.add_profile_window)
            self.add_profile_window.show()


    def match_face_with_database(self, face_encoding):
            conn = db_pool.getconn()
            cursor = conn.cursor()

            # Fetch all users and their encodings
            cursor.execute(" SELECT * FROM users")
            users = cursor.fetchall()

            if not users:
                return None

            matches = []
            for user in users:
                try:
                    db_encoding = pickle.loads(user[10])  
                    face_distance = face_recognition.face_distance([db_encoding], face_encoding)[0]
                    similarity = 1 - face_distance 
                    matches.append((similarity, user))
                except Exception as e:
                    print(f"Error processing user {user[1]} {user[2]}: {e}")
                    continue

            if not matches:
                return None

            matches.sort(reverse=True, key=lambda x: x[0])
            best_match = matches[0]

            if best_match[0] >= 0.6:  # Adjust this threshold as needed
                print(f"Match found: {best_match[1][1]} {best_match[1][2]} with similarity: {best_match[0]:.2f}")
                return best_match[1]
            else:
                print(f"Best match rejected: Similarity {best_match[0]:.2f} below threshold")
                return None

       
    def show_user_info(self, user_info):
        self.user_info_window = QMainWindow()
        uic.loadUi("userinfo.ui", self.user_info_window)

        field_mapping = {
            "fname_field": user_info[1],
            "lname_field": user_info[2],
            "contactnum_field": user_info[3],
            "email_field": user_info[4],
            "b_date": str(user_info[5]),
            "age": str(user_info[6]),
            "brgy_field": user_info[7],
            "province_field": user_info[8],
            "city_field": user_info[9],
            "mid_name": user_info[11],
            "blood_type": user_info[12],
            "birthplace": user_info[13],
            "occupation": user_info[14],
            "nationality": user_info[15],
            "religion": user_info[16],
            "gender": user_info[17],
            "marital": user_info[18],
        }

        for field, value in field_mapping.items():
            label = self.user_info_window.findChild(QLabel, field)
            if label:
                label.setText(str(value))

        # Display the saved face image
        face_image_label = self.user_info_window.findChild(QLabel, "image")
        if face_image_label:
            self.display_saved_face(user_info[0], face_image_label)

        self.populate_parent_info(user_info[0])
        
        back_button = self.user_info_window.findChild(QPushButton, "back_btn")
        if back_button:
            back_button.clicked.connect(self.return_to_login)
            
        self.user_info_window.show()
        self.close()

    def display_saved_face(self, user_id, image_label):
        try:
            conn = db_pool.getconn()
            cursor = conn.cursor()

            # Retrieve the face image from the database
            cursor.execute("SELECT face_image FROM users WHERE id = %s", (user_id,))
            result = cursor.fetchone()

            if result and result[0]:
                # Convert the binary data to QPixmap
                image_data = result[0]
                qimage = QImage.fromData(image_data)
                pixmap = QPixmap.fromImage(qimage)
                
                image_label.setPixmap(pixmap)
            else:
                print("No image found for user ID:", user_id)

        except Exception as e:
            print(f"Error displaying face image: {e}")
        finally:
            if 'conn' in locals():
                conn.close()
                
    def populate_parent_info(self, user_id):
        try:
            conn = db_pool.getconn()
            cursor = conn.cursor()

            # Retrieve father's data (relation = 'Father')
            cursor.execute("""
                SELECT first_name, middle_name, last_name, occupation, birth_date, contact_number 
                FROM parents WHERE user_id = %s AND relation = 'Father'
            """, (user_id,))
            father_data = cursor.fetchone()

            if father_data:
                father_mapping = {
                    "f_fname": father_data[0],
                    "f_midname": father_data[1],
                    "f_lname": father_data[2],
                    "f_occupation": father_data[3],
                    "f_bdate": str(father_data[4]),
                    "f_contactnum": father_data[5],
                }
                for field, value in father_mapping.items():
                    label = self.user_info_window.findChild(QLabel, field)
                    if label:
                        label.setText(value)

            # Retrieve mother's data (relation = 'Mother')
            cursor.execute("""
                SELECT first_name, middle_name, last_name, occupation, birth_date, contact_number 
                FROM parents WHERE user_id = %s AND relation = 'Mother'
            """, (user_id,))
            mother_data = cursor.fetchone()

            if mother_data:
                mother_mapping = {
                    "m_fname": mother_data[0],
                    "m_midname": mother_data[1],
                    "m_lname": mother_data[2],
                    "m_occupation": mother_data[3],
                    "m_bdate": str(mother_data[4]),
                    "m_contactnum": mother_data[5],
                }
                for field, value in mother_mapping.items():
                    label = self.user_info_window.findChild(QLabel, field)
                    if label:
                        label.setText(value)

        except Exception as e:
            print(f"Error fetching parent information: {e}")
        finally:
            if 'conn' in locals():
                db_pool.putconn(conn)

    def return_to_login(self):
        """Return to the login screen."""
        self.user_info_window.close()
        self.login_window = LoginUI()
        self.login_window.show()

    def closeEvent(self, event):
        """Handle window close event."""
        self.timer.stop()
        if self.cap and self.cap.isOpened():
            self.cap.release()
        event.accept()

class RegistrationWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        uic.loadUi("Add profile.ui", self)
        self.setup_ui_elements()
        self.face_encoding = None
        self.captured_face_image = None
        
    def setup_ui_elements(self):
        # Input fields
        self.fname_field = self.findChild(QLineEdit, "fname_field")
        self.mid_name = self.findChild(QLineEdit,"mid_name")
        self.lname_field = self.findChild(QLineEdit, "lname_field")
        self.contactnum_field = self.findChild(QLineEdit, "contactnum_field")
        self.b_date = self.findChild(QDateEdit, "b_date")
        self.blood_type = self.findChild(QLineEdit,"blood_type")
        self.birthplace = self.findChild(QLineEdit,"birthplace")
        self.occupation = self.findChild(QLineEdit,"occupation")
        self.nationality = self.findChild(QLineEdit,"nationality")
        self.religion = self.findChild(QLineEdit,"religion")
        self.email_field = self.findChild(QLineEdit, "email_field")
        self.gender = self.findChild(QComboBox, "gender")
        self.marital = self.findChild(QComboBox, "marital")
        self.brgy_field = self.findChild(QLineEdit,"brgy_field")
        self.province_field = self.findChild(QLineEdit, "province_field")
        self.city_field = self.findChild(QLineEdit, "city_field")

        #Father  
        self.f_fname = self.findChild(QLineEdit,"f_fname")
        self.f_midname = self.findChild(QLineEdit,"f_midname")
        self.f_lname = self.findChild(QLineEdit,"f_lname")
        self.f_occupation = self.findChild(QLineEdit,"f_occupation")
        self.f_contactnum = self.findChild(QLineEdit,"f_contactnum")
        self.f_bdate = self.findChild(QDateEdit, "f_bdate")
        #Mother
        self.m_fname = self.findChild(QLineEdit,"m_fname")
        self.m_midname = self.findChild(QLineEdit,"m_midname")
        self.m_lname = self.findChild(QLineEdit,"m_lname")
        self.m_occupation = self.findChild(QLineEdit,"m_occupation")
        self.m_contactnum = self.findChild(QLineEdit,"m_contactnum")
        self.m_bdate = self.findChild(QDateEdit, "m_bdate")

        # Buttons
        self.scan_face_button = self.findChild(QPushButton, "scan_face_btn")
        self.add_user_button = self.findChild(QPushButton, "add_user_btn")

        # Connect buttons to functions
        self.scan_face_button.clicked.connect(self.scan_face)
        self.add_user_button.clicked.connect(self.register_user)

    def scan_face(self):
        try:
            # Initialize camera
            self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                raise Exception("Cannot access the camera")

            QMessageBox.information(
                self, "Instructions", 
                "Position your face in front of the camera and stay still.\n"
                "Press SPACE when ready, or ESC to cancel."
            )

            while True:
                ret, frame = self.cap.read()
                if not ret:
                    continue

                # Detect face
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                face_locations = face_recognition.face_locations(rgb_frame)

                # Draw rectangles around detected faces
                display_frame = frame.copy()
                for top, right, bottom, left in face_locations:
                    cv2.rectangle(display_frame, (left, top), (right, bottom), (0, 255, 0), 2)

                cv2.imshow("Registration - Press SPACE to capture", display_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC to cancel
                    QMessageBox.warning(self, "Cancelled", "Face scanning cancelled.")
                    break
                elif key == 32 and face_locations:  # SPACE to capture
                    # Get face encoding
                    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
                    if face_encodings:
                        self.face_encoding = face_encodings[0]
                        
                        # Extract and store the face image
                        top, right, bottom, left = face_locations[0]
                        face_image = frame[top:bottom, left:right]
                        
                        # Convert the face image to JPEG format
                        _, buffer = cv2.imencode('.jpg', face_image)
                        self.captured_face_image = buffer.tobytes()
                        
                        QMessageBox.information(self, "Success", "Face captured successfully!")
                        break

            # Release resources
            cv2.destroyAllWindows()
            if self.cap.isOpened():
                self.cap.release()

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to scan face: {str(e)}")
            if self.cap and self.cap.isOpened():
                self.cap.release()
            cv2.destroyAllWindows()


    def register_user(self):
        if self.face_encoding is None:
            QMessageBox.warning(self, "Error", "Please scan your face first")
            return

        try:
            # Calculate age from birth date
            birth_date = self.b_date.date().toPyDate()
            today = date.today()

            # Check if birth date is in the future
            if birth_date > today:
                QMessageBox.warning(self, "Error", "Birth date cannot be in the future")
                return

            age = today.year - birth_date.year - ((today.month, today.day) < (birth_date.month, birth_date.day))

            # Collect user data
            user_data = {
                "first_name": self.fname_field.text().strip().capitalize(),
                "middle_name": self.mid_name.text().strip().capitalize(),
                "last_name": self.lname_field.text().strip().capitalize(),
                "phone_number": self.contactnum_field.text().strip(),
                "b_date": birth_date,
                "blood_type": self.blood_type.text().strip().capitalize(),
                "place_of_birth": self.birthplace.text().strip().capitalize(),
                "occupation": self.occupation.text().strip().capitalize(),
                "nationality": self.nationality.text().strip().capitalize(),
                "religion": self.religion.text().strip().capitalize(),
                "email": self.email_field.text().strip(),
                "age": age,
                "gender": self.gender.currentText(),
                "marital_status": self.marital.currentText(),
                "baranggay": self.brgy_field.text().strip().capitalize(),
                "province": self.province_field.text().strip().capitalize(),
                "city": self.city_field.text().strip().capitalize(),
            }

            # Validate email format
            if "@" not in user_data["email"]:
                QMessageBox.warning(self, "Error", "Invalid email address: Missing '@'")
                return

            # Validate names (must not contain numbers)
            name_fields = ["first_name", "middle_name", "last_name"]
            for field in name_fields:
                if any(char.isdigit() for char in user_data[field]):
                    QMessageBox.warning(self, "Error", f"{field.replace('_', ' ').capitalize()} must not contain numbers")
                    return

            # Validate province and city (must not have numbers)
            if any(char.isdigit() for char in user_data["province"]):
                QMessageBox.warning(self, "Error", "Province must not contain numbers")
                return
            if any(char.isdigit() for char in user_data["city"]):
                QMessageBox.warning(self, "Error", "City must not contain numbers")
                return

            # Validate contact number format
            if not (user_data["phone_number"].startswith("09") and len(user_data["phone_number"]) == 11 and user_data["phone_number"].isdigit()):
                QMessageBox.warning(self, "Error", "Phone number must start with '09', be 11 digits long, and contain only numbers")
                return

            parents_data = [
                {
                    "relation": "Father",
                    "first_name": self.f_fname.text().strip().capitalize(),
                    "middle_name": self.f_midname.text().strip().capitalize(),
                    "last_name": self.f_lname.text().strip().capitalize(),
                    "occupation": self.f_occupation.text().strip(),
                    "birth_date": self.f_bdate.date().toPyDate(),
                    "contact_number": self.f_contactnum.text().strip(),
                },
                {
                    "relation": "Mother",
                    "first_name": self.m_fname.text().strip().capitalize(),
                    "middle_name": self.m_midname.text().strip().capitalize(),
                    "last_name": self.m_lname.text().strip().capitalize(),
                    "occupation": self.m_occupation.text().strip(),
                    "birth_date": self.m_bdate.date().toPyDate(),
                    "contact_number": self.m_contactnum.text().strip(),
                },
            ]

            # Validate parents' names (must not contain numbers)
            for parent in parents_data:
                for field in ["first_name", "middle_name", "last_name"]:
                    if any(char.isdigit() for char in parent[field]):
                        QMessageBox.warning(self, "Error", f"{parent['relation']}'s {field.replace('_', ' ').capitalize()} must not contain numbers")
                        return

            # Validate parents' contact numbers (unique and format)
            contact_numbers = [user_data["phone_number"], parents_data[0]["contact_number"], parents_data[1]["contact_number"]]
            if len(contact_numbers) != len(set(contact_numbers)):
                QMessageBox.warning(self, "Error", "Contact numbers must be unique")
                return
            for num in contact_numbers:
                if not (num.startswith("09") and len(num) == 11 and num.isdigit()):
                    QMessageBox.warning(self, "Error", "All contact numbers must start with '09', be 11 digits long, and contain only numbers")
                    return

            # Convert face encoding and image to binary
            face_embedding_binary = psycopg2.Binary(pickle.dumps(self.face_encoding))
            face_image_binary = psycopg2.Binary(self.captured_face_image)

            conn = db_pool.getconn()
            with conn.cursor() as cursor:
                # Insert user data
                cursor.execute("""
                    INSERT INTO USERS (
                        first_name, middle_name, last_name, phone_number, email, 
                        b_date, age, blood_type, place_of_birth, occupation,
                        nationality, religion, gender, marital_status, baranggay,
                        province, city, face_embedding, face_image
                    ) VALUES (
                        %(first_name)s, %(middle_name)s, %(last_name)s, %(phone_number)s, 
                        %(email)s, %(b_date)s, %(age)s, %(blood_type)s, %(place_of_birth)s,
                        %(occupation)s, %(nationality)s, %(religion)s, %(gender)s, 
                        %(marital_status)s, %(baranggay)s, %(province)s, %(city)s,
                        %(face_embedding)s, %(face_image)s
                    )
                    RETURNING id;
                """, {
                    **user_data,
                    "face_embedding": face_embedding_binary,
                    "face_image": face_image_binary
                })

                user_id = cursor.fetchone()[0]

                # Insert parents data
                for parent in parents_data:
                    cursor.execute("""
                        INSERT INTO PARENTS (
                            user_id, relation, first_name, middle_name, last_name,
                            occupation, birth_date, contact_number
                        ) VALUES (
                            %(user_id)s, %(relation)s, %(first_name)s, %(middle_name)s,
                            %(last_name)s, %(occupation)s, %(birth_date)s, %(contact_number)s
                        );
                    """, {**parent, "user_id": user_id})

                conn.commit()

                QMessageBox.information(
                    self, "Success",
                    f"Registration successful!\nUser ID: {user_id}"
                )

            # Redirect to login screen
            self.hide()
            self.login_window = LoginUI()
            self.login_window.show()

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Registration failed: {str(e)}")
            return


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = LoginUI()
    window.show()
    sys.exit(app.exec_())