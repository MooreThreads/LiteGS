"""Epoch checkpoints and reusable, scored teachers for coverage training."""

import hashlib
import json
import os
from pathlib import Path
import pickle
import random
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from ...io_manager.ply import save_ply
from ...scene.cluster import uncluster
from ...utils.statistic_helper import StatisticsHelperInst
from .budgeted_growth import make_growth_optimizer
from .view_coverage import TrainingCoverage


_FORMAT = "litegs.coverage.v1"
_PARAMETERS = ("xyz", "scale", "rot", "sh_0", "sh_rest", "opacity")
_FEEDBACK = ("feedback_visible_chunks_num", "feedback_binning_allocate_size")
_TILE_CACHES = ("cached_sorted_tile_list", "cached_tiles_blend_count", "cached_complex_tile")


def _read(path):
    try:
        # Memory mapping also lets the CLI read the settings without loading the tensors twice.
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as error:
        raise ValueError(f"Cannot read coverage checkpoint {path}. Use a complete coverage checkpoint or resume native LiteGS with example_train.py.") from error
    if not isinstance(state, dict) or state.get("format") != _FORMAT:
        raise ValueError(f"{path} is not a supported --tailor checkpoint. Use a coverage checkpoint or omit --tailor for native LiteGS.")
    required = {"phase", "options", "scene", "coverage", "coverage_digest", "initial_points", "controller", "epoch",
                "sh_degree", "parameters", "bounds", "optimizer", "scheduler", "feedback", "tiles", "sample",
                "python_rng", "numpy_rng", "torch_rng", "cuda_rng", "generators"}
    if not required.issubset(state) or not isinstance(state["options"], dict):
        raise ValueError(f"Incomplete coverage checkpoint {path}. Resume a complete numeric checkpoint or teacher.pth.")
    return state


def checkpoint_defaults(path, arguments):
    """Only training options are inherited. Input checkpoints and output requests belong to this invocation."""
    saved = _read(path)["options"]
    output_options = {"model_path", "start_checkpoint", "checkpoint_epochs", "save_epochs", "test_epochs"}
    return {key: value for key, value in saved.items() if key in arguments and key not in output_options}


def _write_atomic(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False)
    temp = Path(file.name)
    try:
        with file:
            torch.save(state, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _hash_array(digest, value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    array = np.ascontiguousarray(value)
    digest.update(str((array.dtype.str, array.shape)).encode())
    digest.update(array.reshape(-1).view(np.uint8))


def _digest(arrays):
    digest = hashlib.sha256()
    for array in arrays:
        _hash_array(digest, array)
    return digest.hexdigest()


def _scene_digest(scene, training, held_out, resolution):
    # Bind the effective camera order and pixels, including when a scene is relocated.
    digest = hashlib.sha256()
    for frames in (training, held_out or ()):
        digest.update(json.dumps([(f.id, f.camera_id, f.name) for f in frames]).encode())
        for frame in frames:
            _hash_array(digest, frame.get_viewmatrix())
            _hash_array(digest, scene.cameras[frame.camera_id].get_project_matrix())
            _hash_array(digest, frame.load_image(resolution))
    sparse = scene.source / "sparse/0"
    tracks = sparse / "points3D.bin"
    with (tracks if tracks.is_file() else sparse / "points3D.txt").open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _plain(value):
    # The native LR scheduler stores NumPy scalars. Keep the format weights-only loadable.
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_plain(v) for v in value)
    return value


class CoverageCheckpoints:
    def __init__(self, run, epochs, path):
        if any(not isinstance(e, int) and e != "teacher" for e in epochs):
            raise ValueError("--checkpoint_epochs expects integer epochs or 'teacher' with --tailor")
        self.epochs = set(epochs)
        self.output = Path(run.model.model_path)
        self.generators = (run.generator, run.eval_generator)
        self.options = _plain({**vars(run.model), **vars(run.optimization), **vars(run.pipeline),
                               "seed": run.seed, "tailor_threshold_scale": run.threshold_scale})
        del self.options["model_path"]
        self.options["source_path"] = str(Path(run.model.source_path).resolve())
        self.saved = _read(path) if path is not None else None
        if self.saved is not None:
            if not run.model.model_path:
                raise ValueError("Choose a model output directory with -m when resuming --tailor")
            original = self.saved["options"]
            for key, value in self.options.items():
                if key not in ("source_path", "tailor_threshold_scale") and original.get(key) != value:
                    raise ValueError(f"Checkpoint setting --{key} differs. Resume with its original value {original.get(key)!r}.")
            if self.saved["phase"] in ("refinement", "complete") and original["tailor_threshold_scale"] != run.threshold_scale:
                raise ValueError("Selection already ran. Resume teacher.pth to change --lambda-scale.")
            if self.saved["phase"] == "selection" and (self.output / "point_cloud/finish/point_cloud.ply").exists():
                raise ValueError("Choose a fresh -m directory for the model selected from teacher.pth")

    def match_scene(self, scene, training, held_out, resolution):
        self.scene_id = _scene_digest(scene, training, held_out, resolution)
        if self.saved is not None:
            if self.saved["scene"] != self.scene_id:
                raise ValueError("Checkpoint scene, camera split, images or COLMAP tracks differ. Use the original scene and split.")
            if self.saved["coverage_digest"] != self._coverage_digest(self.saved["coverage"]):
                raise ValueError("Checkpoint coverage weights do not match the saved scene")
            return TrainingCoverage(**self.saved["coverage"])
        return None

    def _coverage_digest(self, coverage):
        data = json.dumps([self.scene_id, coverage], sort_keys=True, allow_nan=False).encode()
        return hashlib.sha256(data).hexdigest()

    def prepare(self, run, xyz, color, frames):
        self.frames = frames
        self.coverage = run.coverage._asdict()
        self.initial_points = _digest((xyz, color))
        controller = run.controller
        self.controller = _plain({**vars(controller), "densify_params": vars(controller.densify_params)})
        self.boundary = controller.densify_params.densify_until
        self.total_epochs = run.total_epochs
        if self.saved is not None:
            state = self.saved
            if self.initial_points != state["initial_points"] or self.controller != state["controller"]:
                raise ValueError("Checkpoint SfM initialization or growth settings differ. Use the original scene and training settings.")
            epoch = state["epoch"]
            teacher = state["phase"] == "selection"
            if (not 0 <= epoch < run.total_epochs or state["phase"] != self._phase(epoch, teacher)
                    or (teacher and epoch != self.boundary) or state["sh_degree"] != min(epoch // 5, run.model.sh_degree)
                    or state["scheduler"]["last_epoch"] != (epoch + 1) * len(run.dataset)):
                raise ValueError("Checkpoint phase, epoch or update count is inconsistent")

    def _phase(self, epoch, teacher):
        if teacher:
            return "selection"
        if epoch == self.total_epochs - 1:
            return "complete"
        return "growth" if epoch < self.boundary else "refinement"

    def save(self, epoch, degree, parameters, bounds, optimizer, scheduler, scores=None):
        teacher = scores is not None
        path = self.output / ("teacher.pth" if teacher else f"chkpnt{epoch}.pth")
        model = {k: p.detach().cpu() for k, p in zip(_PARAMETERS, parameters)}
        numpy_rng = np.random.get_state()
        state = dict(format=_FORMAT, phase=self._phase(epoch, teacher), epoch=epoch, sh_degree=degree,
                     options=self.options, scene=self.scene_id, coverage=self.coverage, coverage_digest=self._coverage_digest(self.coverage),
                     initial_points=self.initial_points,
                     controller=self.controller, parameters=model, bounds=bounds, optimizer=_plain(optimizer.state_dict()),
                     scheduler=_plain(scheduler.state_dict()), feedback={k: getattr(self.frames, k) for k in _FEEDBACK},
                     tiles={k: getattr(StatisticsHelperInst, k) for k in _TILE_CACHES}, sample=StatisticsHelperInst.cur_sample,
                     python_rng=random.getstate(), numpy_rng=(numpy_rng[0], numpy_rng[1].tolist(), *numpy_rng[2:]),
                     torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                     generators=[g.get_state() for g in self.generators])
        if teacher:
            state["scores"] = scores.cpu()
            state["teacher_digest"] = _digest((*model.values(), state["scores"]))
        _write_atomic(path, state)
        print(f"Saved coverage checkpoint {path} (next phase: {state['phase']})")

    def restore(self, run, radius):
        state, self.saved = self.saved, None
        tensors = [state["parameters"][k] for k in _PARAMETERS]
        chunks = tensors[-1].shape[-2:]
        sh_coefficients = (run.model.sh_degree + 1) ** 2 - 1
        shapes = ((3,), (3,), (4,), (1, 3), (sh_coefficients, 3), (1,))
        if (len(chunks) != 2 or chunks[0] < 1 or chunks[1] != run.pipeline.cluster_size or
                any(t.shape != (*leading, *chunks) or t.dtype != torch.float32 for t, leading in zip(tensors, shapes))):
            raise ValueError("Checkpoint primitive shapes differ from the requested model")
        scores = state.get("scores")
        if state["phase"] == "selection":
            if (not isinstance(scores, torch.Tensor) or scores.dtype != torch.float64 or scores.shape != (tensors[-1].numel(),)
                    or _digest((*tensors, scores)) != state.get("teacher_digest")):
                raise ValueError("Checkpoint scores do not match the saved teacher primitive order")
        parameters = tuple(torch.nn.Parameter(p.cuda()) for p in tensors)
        optimizer, scheduler = make_growth_optimizer(parameters, radius, run.optimization, run.pipeline)
        groups = state["optimizer"]["param_groups"]
        if [g["name"] for g in groups] != [g["name"] for g in optimizer.param_groups]:
            raise ValueError("Checkpoint optimizer parameter order differs")
        for group in groups:
            moments = state["optimizer"]["state"].get(group["params"][0])
            if moments and any(moments[k].shape != state["parameters"][group["name"]].shape for k in ("exp_avg", "exp_avg_sq")):
                raise ValueError(f"Checkpoint Adam moments differ from the shape of {group['name']}")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        bounds = tuple(b.cuda() for b in state["bounds"])
        for key in _FEEDBACK:
            getattr(self.frames, key).copy_(state["feedback"][key])
        # Growth consumes and resets its per-primitive statistics before every epoch checkpoint.
        # The per-camera tile order and allocation feedback carry over to the next renderer call.
        if state["phase"] != "complete":
            for key in _TILE_CACHES:
                setattr(StatisticsHelperInst, key, {name: t.cuda() for name, t in state["tiles"][key].items()})
            StatisticsHelperInst.cur_sample = state["sample"]
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        for generator, value in zip(self.generators, state["generators"]):
            generator.set_state(value)
        epoch, degree = state["epoch"], state["sh_degree"]
        if state["phase"] == "selection":
            parameters, bounds = run.select(optimizer, scores.cuda(), epoch, scheduler.last_epoch)
            if epoch in self.epochs:
                self.save(epoch, degree, parameters, bounds, optimizer, scheduler)
        elif state["phase"] == "complete":
            # There is no remaining epoch to trigger the trainer's finish export.
            save_ply(self.output / "point_cloud/finish/point_cloud.ply", *(t.numpy() for t in uncluster(*tensors)))
        print(f"Resumed coverage checkpoint after epoch {epoch} (updates={scheduler.last_epoch})")
        return parameters, optimizer, scheduler, (epoch + 1, degree, bounds)
