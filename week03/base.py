"""
PP-OCRv5 Image Loader for LlamaIndex.

基于 LlamaIndex BaseReader 框架实现的 PP-OCRv5 图片识别 Loader。
支持从图片中提取文字内容，返回 LlamaIndex Document 列表。
"""

from typing import Any, Dict, List, Optional, Union
import os
from pathlib import Path

from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import Document


class PPOCRv5Loader(BaseReader):
    """
    PP-OCRv5 Image Loader - 使用百度飞桨 PP-OCRv5 进行图片文字识别。
    
    该 Loader 从图片文件中提取文字内容，返回适合 RAG 使用的 Document 对象。
    
    Args:
        use_angle_cls (bool): 是否使用方向分类器，默认为 True
        use_gpu (bool): 是否使用 GPU 加速，默认为 False
        lang (str): 识别语言，可选 'ch', 'en', 'japan', 'korean' 等，默认为 'ch'（中文）
        det_limit_side_len (int): 检测模型输入尺寸限制，默认为 960
        det_db_thresh (float): 检测阈值，默认为 0.3
        det_db_box_thresh (float): 文字框置信度阈值，默认为 0.6
        rec_batch_num (int): 识别批处理大小，默认为 6
        
    Example:
        >>> from ppocr_loader import PPOCRv5Loader
        >>> loader = PPOCRv5Loader(lang='ch')
        >>> documents = loader.load_data("path/to/image.png")
        >>> print(documents[0].text)
    """

    def __init__(
        self,
        use_angle_cls: bool = True,
        use_gpu: bool = False,
        lang: str = 'ch',
        det_limit_side_len: int = 960,
        det_db_thresh: float = 0.3,
        det_db_box_thresh: float = 0.6,
        rec_batch_num: int = 6,
        **kwargs: Any
    ) -> None:
        """
        初始化 PP-OCRv5 Loader。
        
        Args:
            use_angle_cls: 是否使用方向分类器
            use_gpu: 是否使用 GPU
            lang: 识别语言
            det_limit_side_len: 检测模型输入尺寸限制
            det_db_thresh: 检测阈值
            det_db_box_thresh: 文字框置信度阈值
            rec_batch_num: 识别批处理大小
        """
        super().__init__(**kwargs)
        
        self.use_angle_cls = use_angle_cls
        self.use_gpu = use_gpu
        self.lang = lang
        self.det_limit_side_len = det_limit_side_len
        self.det_db_thresh = det_db_thresh
        self.det_db_box_thresh = det_db_box_thresh
        self.rec_batch_num = rec_batch_num
        
        self._initialized = False
        self._ppocr = None
        self._text_recognizer = None

    def _initialize(self) -> None:
        """
        懒加载初始化 PaddleOCR 模型。
        只在第一次使用时初始化，避免启动时导入大模型。
        """
        if self._initialized:
            return
            
        try:
            from paddleocr import PaddleOCR
        except ImportError:
            raise ImportError(
                "请先安装 PaddlePaddle 和 PaddleOCR:\n"
                "pip install paddlepaddle\n"
                "pip install paddleocr"
            )
        
        # 初始化 PaddleOCR
        self._ppocr = PaddleOCR(
            use_angle_cls=self.use_angle_cls,
            #use_gpu=self.use_gpu,
            lang=self.lang,
            det_limit_side_len=self.det_limit_side_len,
            det_db_thresh=self.det_db_thresh,
            det_db_box_thresh=self.det_db_box_thresh,
            rec_batch_num=self.rec_batch_num
        )
        
        self._initialized = True

    def load_data(
        self, 
        image_path: Union[str, Path, List[str], List[Path]],
        extra_info: Optional[Dict] = None
    ) -> List[Document]:
        """
        从图片中识别文字并返回 Document 列表。

        Args:
            image_path: 单张图片路径或图片路径列表
            extra_info: 额外的元信息，会合并到每个 Document 的 extra_info 中

        Returns:
            List[Document]: 识别出的文字文档列表
        """
        self._initialize()
        
        # 统一转换为列表
        if isinstance(image_path, (str, Path)):
            image_paths = [str(image_path)]
        else:
            image_paths = [str(p) for p in image_path]
        
        results = []
        
        for img_path in image_paths:
            # 检查文件是否存在
            if not os.path.exists(img_path):
                raise FileNotFoundError(f"图片文件不存在: {img_path}")
            
            # OCR 识别
            ocr_results = self._ppocr.ocr(img_path)
            
            # 提取文字内容
            extracted_texts = []
            bounding_boxes = []
            
            if ocr_results and ocr_results[0]:
                for line in ocr_results[0]:
                    if line:
                        bbox = line[0]  # 边界框坐标
                        text = line[1][0]  # 识别出的文字
                        confidence = line[1][1]  # 置信度
                        
                        extracted_texts.append(text)
                        bounding_boxes.append({
                            'bbox': bbox,
                            'confidence': confidence
                        })
            
            # 合并所有文字（按阅读顺序）
            full_text = '\n'.join(extracted_texts)
            
            # 构建元信息
            doc_extra_info = {
                'source': img_path,
                'image_name': os.path.basename(img_path),
                'num_text_blocks': len(extracted_texts),
                'bounding_boxes': bounding_boxes
            }
            
            # 合并额外信息
            if extra_info:
                doc_extra_info = {**doc_extra_info, **extra_info}
            
            # 创建 Document
            document = Document(
                text=full_text,
                extra_info=doc_extra_info,
                metadata={'source': img_path}
            )
            results.append(document)
        
        return results

    def load_data_per_box(
        self,
        image_path: Union[str, Path],
        extra_info: Optional[Dict] = None
    ) -> List[Document]:
        """
        为每个检测到的文字框创建一个独立的 Document。
        
        适用于需要对每个文本块进行独立处理的场景。
        
        Args:
            image_path: 图片路径
            extra_info: 额外的元信息

        Returns:
            List[Document]: 每个文字框对应的文档列表
        """
        self._initialize()
        
        img_path = str(image_path)
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"图片文件不存在: {img_path}")
        
        # OCR 识别
        ocr_results = self._ppocr.ocr(img_path, cls=True)
        
        results = []
        
        if ocr_results and ocr_results[0]:
            for idx, line in enumerate(ocr_results[0]):
                if line:
                    bbox = line[0]
                    text = line[1][0]
                    confidence = line[1][1]
                    
                    doc_extra_info = {
                        'source': img_path,
                        'image_name': os.path.basename(img_path),
                        'box_index': idx,
                        'bbox': bbox,
                        'confidence': confidence
                    }
                    
                    if extra_info:
                        doc_extra_info = {**doc_extra_info, **extra_info}
                    
                    document = Document(
                        text=text,
                        extra_info=doc_extra_info,
                        metadata={
                            'source': img_path,
                            'box_index': idx
                        }
                    )
                    results.append(document)
        
        return results

    def detect_and_recognize(
        self,
        image_path: Union[str, Path]
    ) -> Dict[str, Any]:
        """
        执行完整的 OCR 识别，返回详细结果。
        
        包含边界框、文字内容、置信度等信息。
        
        Args:
            image_path: 图片路径
            
        Returns:
            Dict: 包含识别结果的字典
        """
        self._initialize()
        
        img_path = str(image_path)
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"图片文件不存在: {img_path}")
        
        ocr_results = self._ppocr.ocr(img_path, cls=True)
        
        text_blocks = []
        if ocr_results and ocr_results[0]:
            for line in ocr_results[0]:
                if line:
                    text_blocks.append({
                        'bbox': line[0],
                        'text': line[1][0],
                        'confidence': line[1][1]
                    })
        
        return {
            'source': img_path,
            'image_name': os.path.basename(img_path),
            'full_text': '\n'.join([b['text'] for b in text_blocks]),
            'text_blocks': text_blocks,
            'num_blocks': len(text_blocks)
        }


# 注册为 LlamaIndex 官方 Reader（可选）
# 这样可以通过 SimpleDirectoryReader 的 file_extractor 参数使用
PPOCRv5Loader.registered_members = {
    'ppocr': PPOCRv5Loader
}
