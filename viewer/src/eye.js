// The camera's lens, and the chest bone kept where it is on the screen.
import { Vector3 } from "three";

export const FOV = 20, FOVS = [1, 30, 1]; // degrees; the narrowest is almost without perspective
const FRAMED = 28, ROOM = 5; // the lens the distances of the views are for; m drawn before and behind the point looked at
const half = degrees => Math.tan((degrees * Math.PI) / 360);

export class Eye {
  constructor(camera, orbit) { Object.assign(this, { camera, orbit, ride: false, last: null }); }

  get reach() { return half(FRAMED) / half(this.camera.fov); } // how much farther away the camera has to stand than with that lens

  set fov(v) { // from as far away as keeps the size of what is looked at
    const { camera, orbit } = this, was = this.reach;
    (camera.fov = v), camera.position.sub(orbit.target).multiplyScalar(this.reach / was).add(orbit.target), camera.updateProjectionMatrix();
  }
  get fov() { return this.camera.fov; }

  centre(bone) { // to the middle of the screen, from where it stays (follow). bone: null without a baked model
    this.last = null;
    if (this.ride && bone) this.shift((this.last = bone.getWorldPosition(new Vector3())).clone().sub(this.orbit.target));
  }

  // Each frame, after the bones moved and before the orbit
  follow(bone) {
    const { camera, orbit } = this;
    if (this.ride && bone) { const p = bone.getWorldPosition(new Vector3()); this.shift(p.clone().sub(this.last ?? p)), (this.last = p); }
    const d = camera.position.distanceTo(orbit.target);
    (camera.near = Math.max(d - ROOM, 0.01)), (camera.far = Math.max(d + ROOM, 50)), camera.updateProjectionMatrix(); // a narrow lens stands far away
  }

  shift(by) { this.camera.position.add(by), this.orbit.target.add(by); }
}
