from __future__ import annotations

import sys
import argparse
from dataclasses import dataclass
from time import sleep, time

import cv2

import lanes
from models.lane import Lane

try:
    import env
except ImportError:
    print("env.py is missing")
    sys.exit(1)


@dataclass
class Context:
    time_started: float
    delta: float
    detect_delta: float
    update_delta: float
    parent: TrafficManager


class TrafficManager:
    def __init__(self) -> None:
        self.time_started = time()
        self.last_tick_time = 0
        self.last_detect_time = 0
        self.last_update_time = 0
        self.frame_counter = 0
        self.group_groups()
        self.total_groups = len(self.groups)

    def group_groups(self) -> None:
        """
        Group group-able lanes together into groups.
        """
        self.groups: dict[int, list[Lane]] = {}
        no_groups: list[Lane] = []
        unused_group = 0

        for lane in lanes.LANES:
            if lane.group is None:
                no_groups.append(lane)
                continue
            if self.groups.get(lane.group) is None:
                if lane.group >= unused_group:
                    unused_group = lane.group + 1
                self.groups[lane.group] = [lane]
            else:
                self.groups[lane.group].append(lane)

        for lane in no_groups:
            self.groups[unused_group] = [lane]
            unused_group += 1

    def start(self) -> None:
        
        # Starts all lanes
        for lane in lanes.LANES:
            lane.start()

    def tick(self) -> None:
        now = time()
        context = Context(
            time_started=self.time_started,
            delta=now - self.last_tick_time,
            detect_delta=now - self.last_detect_time,
            update_delta=now - self.last_update_time,
            parent=self,
        )

        # Detect all objects
        if context.detect_delta >= env.DETECT_INTERVAL:
            self.detect()
            self.last_detect_time = now

        # Update timer logic
        if context.update_delta >= env.UPDATE_INTERVAL:
            self.update(context)
            self.last_update_time = now

        self.last_tick_time = now

    def detect(self) -> None:
        for lane in lanes.LANES:
            # process each lanes and get the processed frames
            frame = lane.process_and_get_frame()

            if frame is not None:
                self.frame_counter += 1

                # Only show preview if enabled in env
                if env.SHOW_PREVIEW:
                    cv2.imshow(f"Lane {lane.group} (Source {lane.source})", frame)

                    # Check for 'q' key only if preview is shown
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print(
                            f"\nExiting... Total frames processed: {self.frame_counter}"
                        )
                        for lane in lanes.LANES:
                            lane.stop()
                        cv2.destroyAllWindows()
                        sys.exit(0)

    def update(self, context: Context) -> None:

        group_metrics = {}
        total_vehicles = 0

        for group_id, lanes in self.groups.items():
            group_count = sum(lane.count for lane in lanes)
            group_metrics[group_id] = {
                "count": group_count,
                "lanes": lanes,
                "avg_count": group_count / len(lanes) if lanes else 0,
            }
            total_vehicles += group_count

        # Calculate wait times
        print("\n" + "=" * 60)
        print(
            f"Traffic Update - Time: {context.time_started:.1f}s elapsed | Frames: {self.frame_counter}"
        )
        print("=" * 60)

        if total_vehicles == 0:
            # No traffic - use minimum times for all
            print("No vehicles detected - using minimum wait times")
            for group_id, metrics in group_metrics.items():
                lanes = metrics["lanes"]
                min_time = min(lane.min_wait_time for lane in lanes)
                print(f"Group {group_id}: {min_time}s (IDLE)")
        else:
            # Calculate proportional timings
            for group_id, metrics in group_metrics.items():
                count = metrics["count"]
                lanes = metrics["lanes"]

                # Get lane timing parameters (use first lane's settings as reference)
                ref_lane = lanes[0]
                min_time = ref_lane.min_wait_time
                base_time = ref_lane.base_wait_time
                max_time = ref_lane.max_wait_time

                if count == 0:
                    # Idle group - use minimal time with idle multiplier
                    wait_time = min_time
                    status = "IDLE"
                else:
                    # Calculate proportional time based on traffic share
                    traffic_ratio = count / total_vehicles

                    # Base calculation: proportional to vehicle count
                    proportional_time = base_time * (
                        count / max(1, total_vehicles / len(self.groups))
                    )

                    # Boost for high-density groups
                    if traffic_ratio > 0.5:
                        proportional_time *= 1.3
                    elif traffic_ratio > 0.3:
                        proportional_time *= 1.15

                    # Apply bounds
                    wait_time = max(min_time, min(max_time, proportional_time))

                    # Determine status
                    if count <= ref_lane.low_threshold:
                        status = "LOW"
                    elif count <= ref_lane.moderate_threshold:
                        status = "MODERATE"
                    elif count <= ref_lane.high_threshold:
                        status = "HIGH"
                    else:
                        status = "CRITICAL"

                print(
                    f"Group {group_id}: {int(wait_time)}s | "
                    f"Vehicles: {count} | Status: {status}"
                )

                # Show individual lane breakdowns
                for lane in lanes:
                    print(f"  └─ Lane {lane.source}: {lane.count} vehicles")

        print("=" * 60 + "\n")

def list_cameras():
    """List all available camera devices and exit."""
    try:
        from cv2_enumerate_cameras import enumerate_cameras
        
        print("Available Camera Devices:")
        print("=" * 50)
        camera_list = enumerate_cameras()
        
        if not camera_list:
            print("No cameras found.")
        else:
            for camera_info in camera_list:
                print(f"  Index: {camera_info.index:2d} | Name: {camera_info.name}")
        
        print("=" * 50)
    except ImportError:
        print("Error: cv2_enumerate_cameras module not found.")
        print("Install it with: pip install opencv-enumerate-cameras")
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Traffic Management System - Vehicle Detection and Light Timing",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--list-cameras", "-l",
        action="store_true",
        help="List all available camera devices and exit"
    )
    
    args = parser.parse_args()
    
    # Handle list cameras command
    if args.list_cameras:
        list_cameras()
        sys.exit(0)
    
    # Default action
    tm = TrafficManager()
    tm.start()
    
    print("Starting Traffic Manager...")
    print(f"Preview mode: {'ENABLED' if env.SHOW_PREVIEW else 'DISABLED'}")
    print("Press 'q' to quit" if env.SHOW_PREVIEW else "Press Ctrl+C to quit")
    print()
    
    try:
        while True:
            tm.tick()
            sleep(0.01)
    except KeyboardInterrupt:
        print(f"\n\nShutting down... Total frames processed: {tm.frame_counter}")
        for lane in lanes.LANES:
            lane.stop()
        cv2.destroyAllWindows()