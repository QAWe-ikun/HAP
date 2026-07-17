"""
SceneReVis 热力图训练数据生成器

从 3D-FUTURE 场景 JSON 生成训练数据:
  - 剔除目标物体后的房间俯视图 (plane_image)
  - 物体位置的高斯 GT 热力图 (mask)
  - 物体描述文本 (object_desc)

使用流程:
  Phase 1 (渲染): python generate_data.py --config config.yaml --phase 1
  Phase 2 (VLM):  python generate_data.py --config config.yaml --phase 2
  输出: {output_dir}/{split}/{scene_name}/plane_images/ + masks/ + {split}.json
"""
import os
import json
import tqdm
import random
import logging
import warnings
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional

if not os.environ.get("PYOPENGL_PLATFORM"):
    os.environ["PYOPENGL_PLATFORM"] = "egl"

warnings.filterwarnings("ignore", category=UserWarning, module="trimesh")
warnings.filterwarnings("ignore", category=UserWarning, module="pyrender")

# 日志配置
LOG_DIR = Path("logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
log_file = LOG_DIR / f"generate_heatmap_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

logger = logging.getLogger("HeatmapDataGenerator")
logger.setLevel(logging.DEBUG)

# 避免重复添加 handler
if not logger.handlers:
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    ))
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(console_handler)

from .components.scene_builder import SceneBuilder
from .components.renderer import OrthoRenderer
from .components.heatmap_generator import HeatmapGenerator
from .components.sample_saver import SampleSaver
from .components.text_processor import TextProcessor


class HeatmapDataGenerator:
    """热力图训练数据生成器"""

    def __init__(self, config: Dict[str, Any]):
        data_config = config.get("data", {})
        gen_config = config.get("generation", {})

        self.scene_dir = Path(data_config.get("scene_dir", ""))
        self.model_dir = Path(data_config.get("model_dir", ""))
        self.output_dir = Path(data_config.get("output_dir", ""))

        self.output_dir.mkdir(parents=True, exist_ok=True)
        for split in ["train", "val", "test"]:
            (self.output_dir / split).mkdir(parents=True, exist_ok=True)

        image_size = gen_config.get("image_size", 1024)

        self.scene_builder = SceneBuilder(self.model_dir)

        self.renderer = OrthoRenderer(image_size=image_size)

        self.heatmap_generator = HeatmapGenerator(
            image_size=image_size,
            sigma=gen_config.get("heatmap_sigma", 15.0),
        )

        self.sample_saver = SampleSaver(self.output_dir)

        # 文本处理器：从 metadata 加载丰富的物体描述
        metadata_dir = data_config.get("metadata_dir", self.model_dir.parent / "metadata")
        text_config = gen_config.get("text", {})
        self.text_processor = TextProcessor(
            metadata_dir=Path(metadata_dir),
            use_summary=text_config.get("use_summary", True),
            use_prompts=text_config.get("use_prompts", True),
            use_simple_descs=text_config.get("use_simple_descs", True),
            augmentation_prob=text_config.get("augmentation_prob", 0.5),
        )

        # 数据集划分比例
        split_ratio = gen_config.get("split_ratio", {"train": 0.8, "val": 0.1, "test": 0.1})
        self.train_ratio = split_ratio.get("train", 0.8)
        self.val_ratio = split_ratio.get("val", 0.1)

        # 每个场景最多处理的物体数
        self.max_object_nums = gen_config.get("max_object_nums", 5)
        self.max_scenes = gen_config.get("max_scenes")

        trajectory_config = gen_config.get("trajectory", {})
        self.trajectory_enabled = trajectory_config.get("enabled", True)
        self.trajectory_min_objects = int(trajectory_config.get("min_removed_objects", 2))
        self.trajectory_order = trajectory_config.get("order", "footprint_desc")

        # 是否使用物体尺寸自适应 sigma
        self.adaptive_sigma = gen_config.get("adaptive_sigma", False)

        # VLM 描述生成配置
        vlm_config = gen_config.get("vlm", {})
        self.use_vlm = vlm_config.get("enabled", False)
        self.vlm_client = None
        if self.use_vlm:
            backend = vlm_config.get("backend", "api")
            vlm_model_path = vlm_config.get("model_path", "")
            backend_ready = backend == "api" or (vlm_model_path and Path(vlm_model_path).exists())
            if backend_ready:
                from .components.vlm_client import VLMClient
                try:
                    self.vlm_client = VLMClient(
                        model_path=vlm_model_path,
                        backend=backend,
                        max_tokens=vlm_config.get("max_tokens", 256),
                        temperature=vlm_config.get("temperature", 0.7),
                        cache_enabled=vlm_config.get("cache_enabled", True),
                        cache_path=self.output_dir / "vlm_desc_cache.json",
                        api_base_url=vlm_config.get("api_base_url") or None,
                        api_key_env=vlm_config.get("api_key_env", "DASHSCOPE_API_KEY"),
                        api_model=vlm_config.get("api_model", "qwen3.7-max-2026-06-08"),
                        api_workers=vlm_config.get("api_workers", 8),
                        api_timeout=vlm_config.get("api_timeout", 120),
                        api_max_retries=vlm_config.get("api_max_retries", 5),
                        api_image_size=vlm_config.get("api_image_size", 768),
                        enable_thinking=vlm_config.get("enable_thinking", False),
                        env_file=vlm_config.get("env_file") or None,
                    )
                    logger.info(
                        "VLM 描述生成已配置: backend=%s, model=%s",
                        backend,
                        vlm_config.get("api_model", vlm_model_path),
                    )
                except Exception as e:
                    logger.warning(f"VLM 客户端初始化失败: {e}")
                    self.use_vlm = False
            else:
                logger.warning(f"VLM 模型路径无效: {vlm_model_path}")
                self.use_vlm = False

        # 随机种子
        self.seed = gen_config.get("seed", 42)
        self.append_metadata = gen_config.get("append_metadata", False)
        random.seed(self.seed)
        np.random.seed(self.seed)

    @staticmethod
    def _remove_object_from_scene(scene, obj):
        """从场景副本中删除指定物体"""
        new_scene = scene.copy()
        geom_name = getattr(obj, "geom_name", f"obj_{obj.jid}")
        if geom_name in new_scene.geometry:
            del new_scene.geometry[geom_name]
        return new_scene

    @staticmethod
    def _remove_objects_from_scene(scene, objects):
        """Return a scene copy with every listed object removed."""
        new_scene = scene.copy()
        for obj in objects:
            geom_name = getattr(obj, "geom_name", f"obj_{obj.jid}")
            if geom_name in new_scene.geometry:
                del new_scene.geometry[geom_name]
        return new_scene

    def _order_trajectory_objects(self, objects):
        """Choose a stable scene-construction order for removed objects."""
        ordered = list(objects)
        if self.trajectory_order == "footprint_desc":
            ordered.sort(
                key=lambda obj: float(obj.size[0]) * float(obj.size[2]),
                reverse=True,
            )
        elif self.trajectory_order == "random":
            random.shuffle(ordered)
        else:
            raise ValueError(f"Unsupported trajectory order: {self.trajectory_order}")
        return ordered

    def _build_trajectory_scenes(self, scene, selected_objects, step_index):
        """Build the before/after states for one autoregressive completion step."""
        if not 0 <= step_index < len(selected_objects):
            raise IndexError(f"trajectory step out of range: {step_index}")
        before_scene = self._remove_objects_from_scene(
            scene, selected_objects[step_index:]
        )
        after_scene = self._remove_objects_from_scene(
            scene, selected_objects[step_index + 1:]
        )
        return before_scene, after_scene

    def _get_splits(self, n: int) -> List[str]:
        """根据比例生成划分列表"""
        n_train = int(n * self.train_ratio)
        n_val = int(n * self.val_ratio)
        return ["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val)

    def _render_scene(self, json_path: Path, split: str) -> List[Dict]:
        """渲染单个场景，收集所有物体结果（不调用 VLM，不保存到磁盘）

        Returns:
            结果列表，每项包含渲染图像和元数据。空列表表示跳过该场景。
        """
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                scene_data = json.load(f)
        except Exception as e:
            logger.debug(f"无法加载 {json_path}: {e}")
            return []

        scene, objects = self.scene_builder.build_scene(scene_data)
        if not objects:
            return []

        bounds_bottom = self.scene_builder.extract_bounds_bottom(scene_data)
        if not bounds_bottom:
            return []

        scene_name = json_path.stem

        # 筛选地面物体
        floor_objects = [obj for obj in objects if obj.is_on_floor]
        if len(floor_objects) < self.trajectory_min_objects:
            return []

        # 渲染完整场景俯视图（VLM Phase 2 需要）
        original_image = self.renderer.render_top_view(scene, bounds_bottom)

        random.shuffle(floor_objects)
        selected_objects = floor_objects[:self.max_object_nums]
        if self.trajectory_enabled:
            selected_objects = self._order_trajectory_objects(selected_objects)
        results = []

        trajectory_id = f"{scene_name}_trajectory_000"
        selected_ids = [obj.geom_name for obj in selected_objects]

        for step_index, target_obj in enumerate(selected_objects):
            if self.trajectory_enabled:
                # Before state: previously restored objects are present; the current
                # target and all future trajectory objects are still absent.
                # After state adds exactly the current target and still omits future objects.
                before_scene, after_scene = self._build_trajectory_scenes(
                    scene, selected_objects, step_index
                )
            else:
                before_scene = self._remove_object_from_scene(scene, target_obj)
                after_scene = scene

            # 渲染当前补全步骤的 before / after 场景
            plane_image = self.renderer.render_top_view(before_scene, bounds_bottom)
            if plane_image is None:
                continue
            after_image = self.renderer.render_top_view(after_scene, bounds_bottom)
            if after_image is None:
                continue

            cx, cz, ortho_scale = self.heatmap_generator.compute_room_params(bounds_bottom)
            peak_row, peak_col = self.heatmap_generator.world_to_pixel(
                target_obj.pos[0],
                target_obj.pos[2],
                cx,
                cz,
                ortho_scale,
            )
            gt_center_source = "world_pos_projection"
            sigma_pixels = (
                self.heatmap_generator.object_sigma_pixels(target_obj.size, bounds_bottom)
                if self.adaptive_sigma
                else self.heatmap_generator.sigma
            )
            heatmap = self.heatmap_generator.generate_from_pixel(
                peak_row, peak_col, sigma=sigma_pixels
            )

            if heatmap is None or heatmap.max() == 0:
                continue

            # 渲染物体参考图
            object_image = self.renderer.render_object_reference(
                target_obj.mesh, bounds_bottom
            )
            if object_image is None:
                continue

            # TextProcessor 描述（默认）
            tp_desc = self.text_processor.get_description(
                target_obj.model_id, target_obj.desc
            )

            # 被移除物体的 3D 元数据
            removed_object = {
                "instance_id": target_obj.instance_id,
                "geom_name": target_obj.geom_name,
                "jid": target_obj.jid,
                "model_id": target_obj.model_id,
                "desc": target_obj.desc,
                "pos": target_obj.pos,
                "rot": target_obj.rot,
                "size": target_obj.size,
                "gt_center_source": gt_center_source,
                "gt_pixel_center": [float(peak_col), float(peak_row)],
            }

            trajectory = {
                "trajectory_id": trajectory_id,
                "step_index": step_index,
                "total_steps": len(selected_objects),
                "initial_removed_object_ids": selected_ids,
                "placed_before_object_ids": selected_ids[:step_index],
                "remaining_after_object_ids": selected_ids[step_index + 1:],
                "order": self.trajectory_order if self.trajectory_enabled else "single_object",
            }

            results.append({
                "scene_name": scene_name,
                "split": split,
                "obj_id": f"{target_obj.instance_id:04d}_{target_obj.jid}",
                "plane_image": plane_image,
                "heatmap": heatmap,
                "object_image": object_image,
                "original_image": original_image,
                "after_image": after_image,
                "removed_object": removed_object,
                "trajectory": trajectory,
                "object_desc": tp_desc,
                "text_source": "text_processor",
            })

        return results

    # ================================================================
    # Phase 1: 渲染
    # ================================================================

    def run_phase1(self):
        """Phase 1: 渲染所有场景，保存图像和 TextProcessor 描述

        输出:
          {output_dir}/{split}/{scene_name}/
            plane_images/  masks/  object_images/  original_images/
          {output_dir}/{split}/{split}.json
        """
        logger.info("=" * 60)
        logger.info("Phase 1: 渲染所有场景")
        logger.info(f"场景目录: {self.scene_dir}")
        logger.info(f"模型目录: {self.model_dir}")
        logger.info(f"输出目录: {self.output_dir}")
        logger.info("=" * 60)

        json_files = sorted(self.scene_dir.glob("*.json"))
        if not json_files:
            logger.error(f"在 {self.scene_dir} 中未找到 JSON 文件")
            return

        random.Random(self.seed).shuffle(json_files)
        if self.max_scenes is not None:
            json_files = json_files[:max(0, int(self.max_scenes))]

        n = len(json_files)
        splits = self._get_splits(n)
        logger.info(f"共 {n} 个场景: "
                     f"train={splits.count('train')}, "
                     f"val={splits.count('val')}, "
                     f"test={splits.count('test')}")

        for idx, json_path in enumerate(tqdm.tqdm(json_files, desc="Phase 1 渲染")):
            split = splits[idx]
            results = self._render_scene(json_path, split)

            for r in results:
                scene_dir = self.output_dir / r["split"] / r["scene_name"]
                self.sample_saver.save_sample(
                    scene_dir=scene_dir,
                    obj_id=r["obj_id"],
                    plane_image=r["plane_image"],
                    heatmap=r["heatmap"],
                    object_desc=r["object_desc"],
                    object_image=r["object_image"],
                    split=r["split"],
                    scene_name=r["scene_name"],
                    original_image=r["original_image"],
                    after_image=r["after_image"],
                    removed_object=r["removed_object"],
                    text_source=r["text_source"],
                    trajectory=r["trajectory"],
                )

            if (idx + 1) % 500 == 0:
                logger.info(
                    f"  已处理 {idx + 1}/{n} 场景，"
                    f"已收集 {self.sample_saver.sample_counter} 个样本"
                )

        # 保存元数据 JSON
        for split_name in ["train", "val", "test"]:
            self.sample_saver.save_split_json(split_name, append=self.append_metadata)

        logger.info("=" * 60)
        logger.info(f"Phase 1 完成! 共生成 {self.sample_saver.sample_counter} 个训练样本")
        logger.info(f"输出: {self.output_dir}")
        if self.use_vlm:
            logger.info(f"下一步: python generate_data.py --config config.yaml --phase 2")
        logger.info("=" * 60)

    # ================================================================
    # Phase 2: VLM 批量描述
    # ================================================================

    def run_phase2(
        self,
        vlm_batch_size: int = 256,
        splits: Optional[List[str]] = None,
        limit_per_split: Optional[int] = None,
        refresh: bool = False,
    ):
        """Phase 2: 加载 Phase 1 数据，批量 VLM 描述生成

        读取 {split}.json，对 text_source=="text_processor" 的样本
        批量调用 VLM，更新 object_desc 和 text_source。

        Args:
            vlm_batch_size: VLM 批量推理的批次大小
            splits: splits to process; defaults to train, val, and test
            limit_per_split: optional smoke-test limit for each split
            refresh: regenerate samples that already have a VLM description
        """
        if not self.use_vlm or self.vlm_client is None:
            logger.error("VLM 未启用，无法执行 Phase 2")
            return

        logger.info("=" * 60)
        logger.info("Phase 2: 批量 VLM 描述生成")
        logger.info(f"数据目录: {self.output_dir}")
        logger.info(f"VLM batch_size: {vlm_batch_size}")
        logger.info("=" * 60)

        # 预加载 VLM 模型
        logger.info("加载 VLM 模型...")
        self.vlm_client._load_model()
        logger.info("VLM 模型加载完成")

        vlm_count = 0
        tp_count = 0
        total_updated = 0

        split_names = splits or ["train", "val", "test"]
        invalid_splits = set(split_names) - {"train", "val", "test"}
        if invalid_splits:
            raise ValueError(f"Invalid VLM splits: {sorted(invalid_splits)}")

        for split_name in split_names:
            json_path = self.output_dir / split_name / f"{split_name}.json"
            if not json_path.exists():
                logger.warning(f"跳过 {split_name}: {json_path} 不存在")
                continue

            with open(json_path, 'r', encoding='utf-8') as f:
                samples = json.load(f)

            # 筛选需要 VLM 处理的样本
            pending = [
                (i, s) for i, s in enumerate(samples)
                if refresh or s.get("text_source", "text_processor") == "text_processor"
            ]
            if limit_per_split is not None:
                pending = pending[:max(0, limit_per_split)]

            if not pending:
                logger.info(f"{split_name}: 所有样本已有 VLM 描述，跳过")
                continue

            logger.info(
                f"{split_name}: {len(pending)}/{len(samples)} 个样本待 VLM 处理"
            )

            # 分批处理
            from PIL import Image

            for batch_start in tqdm.tqdm(
                range(0, len(pending), vlm_batch_size),
                desc=f"Phase 2 {split_name}",
            ):
                batch = pending[batch_start:batch_start + vlm_batch_size]
                vlm_items = []

                for _, sample in batch:
                    scene_dir = self.output_dir / sample["scene_dir"]

                    # 加载图像
                    after_relpath = sample.get(
                        "after_image_path", sample.get("original_image_path", "")
                    )
                    after_path = scene_dir / after_relpath
                    plane_path = scene_dir / sample["plane_image_path"]
                    object_path = scene_dir / sample["object_image_path"]

                    after_img = None
                    if after_path.exists():
                        after_img = np.array(Image.open(after_path).convert("RGB"))

                    plane_img = np.array(Image.open(plane_path).convert("RGB"))
                    object_img = np.array(Image.open(object_path).convert("RGB"))

                    cache_key = (
                        f"{self.vlm_client.api_model}:"
                        f"{sample.get('scene_name', '')}:"
                        f"{sample['sample_id'].replace('obj_', '')}"
                    )

                    vlm_items.append({
                        "cache_key": cache_key,
                        "before_image": plane_img,
                        "after_image": after_img,
                        "object_image": object_img,
                        "desc": sample.get("removed_object", {}).get("desc", ""),
                    })

                # 批量 VLM 推理
                vlm_descs = self.vlm_client.get_cached_or_generate_batch(vlm_items)

                # 更新样本描述
                for (idx, sample), vlm_desc in zip(batch, vlm_descs):
                    if vlm_desc:
                        samples[idx]["object_desc"] = vlm_desc
                        samples[idx]["text_source"] = "vlm_api"
                        samples[idx]["text_model"] = self.vlm_client.api_model
                        vlm_count += 1
                    else:
                        tp_count += 1

                total_updated += len(batch)
                logger.info(
                    f"  {split_name} 进度: {total_updated}/{len(pending)} | "
                    f"VLM: {vlm_count}, TextProcessor: {tp_count}"
                )

            # 写回 JSON
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(samples, f, ensure_ascii=False, indent=2)

            logger.info(f"{split_name}: 已更新 {json_path}")

        logger.info("=" * 60)
        logger.info(
            f"Phase 2 完成! VLM={vlm_count}, TextProcessor={tp_count}"
        )
        logger.info("=" * 60)
