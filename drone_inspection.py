import cv2
import numpy as np
from datetime import datetime
import os

class DroneInspectionSystem:
    def __init__(self):
        """Initialize the Drone Visual Inspection System"""
        self.cap = None
        self.running = False
        self.captured_frames = []
        
        # Create directory for captured images
        if not os.path.exists('captured_frames'):
            os.makedirs('captured_frames')
    
    def detect_and_highlight(self, frame):
        """
        Detect edges and contours, then highlight them with colored indicators
        Red: Edges detected
        Yellow: Shape contours detected
        """
        # Convert to grayscale for edge detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Detect edges using Canny edge detection
        edges = cv2.Canny(blurred, 50, 150)
        
        # Find contours for shape detection
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Create annotated frame
        annotated_frame = frame.copy()
        
        # Highlight edges in red
        annotated_frame[edges != 0] = [0, 0, 255]  # Red color for edges
        
        # Draw yellow contours for detected shapes
        cv2.drawContours(annotated_frame, contours, -1, (0, 255, 255), 2)  # Yellow contours
        
        return annotated_frame, len(contours)
    
    def add_info_overlay(self, frame, num_objects):
        """Add information overlay to the frame"""
        # Add semi-transparent info bar at top
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], 60), (0, 0, 0), -1)
        frame_with_overlay = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        # Add text information
        cv2.putText(frame_with_overlay, "DRONE VISUAL INSPECTION SYSTEM", 
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame_with_overlay, f"Objects Detected: {num_objects}", 
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # Add legend at bottom
        legend_y = frame.shape[0] - 60
        cv2.rectangle(frame_with_overlay, (0, legend_y), (frame.shape[1], frame.shape[0]), (0, 0, 0), -1)
        cv2.putText(frame_with_overlay, "RED: Edges | YELLOW: Contours | Press 'C' to Capture | Press 'Q' to Quit", 
                    (10, legend_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame_with_overlay, f"Captured: {len(self.captured_frames)} frames", 
                    (10, legend_y + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        return frame_with_overlay
    
    def capture_frame(self, frame):
        """Save the current annotated frame"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"captured_frames/inspection_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        self.captured_frames.append(filename)
        print(f"Frame captured: {filename}")
        
        # Display captured frame in a separate window
        cv2.imshow('Captured Frame', frame)
        cv2.waitKey(2000)  # Display for 2 seconds
        cv2.destroyWindow('Captured Frame')
    
    def start(self):
        """Start the inspection system"""
        print("=" * 60)
        print("DRONE VISUAL INSPECTION SYSTEM")
        print("=" * 60)
        print("Initializing camera...")
        
        # Open camera (0 is default camera, change if needed)
        self.cap = cv2.VideoCapture(0)
        
        if not self.cap.isOpened():
            print("ERROR: Cannot open camera")
            return
        
        # Set camera resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print("Camera opened successfully!")
        print("\nControls:")
        print("  - Press 'C' to capture current frame")
        print("  - Press 'Q' to quit")
        print("\nStarting live feed...\n")
        
        self.running = True
        
        try:
            while self.running:
                # Read frame from camera
                ret, frame = self.cap.read()
                
                if not ret:
                    print("ERROR: Failed to read frame")
                    break
                
                # Detect and highlight objects
                annotated_frame, num_objects = self.detect_and_highlight(frame)
                
                # Add information overlay
                display_frame = self.add_info_overlay(annotated_frame, num_objects)
                
                # Display the frame
                cv2.imshow('Drone Visual Inspection', display_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == ord('Q'):
                    print("\nShutting down...")
                    self.running = False
                elif key == ord('c') or key == ord('C'):
                    self.capture_frame(display_frame)
        
        except KeyboardInterrupt:
            print("\nInterrupted by user...")
        
        finally:
            self.stop()
    
    def stop(self):
        """Clean up resources"""
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
        
        print("\n" + "=" * 60)
        print(f"Session ended. Total frames captured: {len(self.captured_frames)}")
        if self.captured_frames:
            print("\nCaptured frames saved in 'captured_frames' directory:")
            for frame_file in self.captured_frames:
                print(f"  - {frame_file}")
        print("=" * 60)


def main():
    """Main entry point"""
    # Create and start the inspection system
    inspection_system = DroneInspectionSystem()
    inspection_system.start()


if __name__ == "__main__":
    main()