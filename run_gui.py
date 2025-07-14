#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PhenoBERT GUI运行脚本
解决路径和模型加载问题
"""

import os
import sys
import tkinter as tk
from tkinter import ttk, scrolledtext, filedialog, messagebox

# 添加phenobert路径到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
phenobert_utils_path = os.path.join(current_dir, 'phenobert', 'utils')
sys.path.insert(0, phenobert_utils_path)

class PhenoBERTGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("PhenoBERT 表型识别工具")
        self.root.geometry("800x600")
        
        # 初始化模型
        self.model_loaded = False
        self.init_model()
        
        # 创建界面
        self.create_widgets()
    
    def init_model(self):
        """初始化模型"""
        try:
            print("正在加载PhenoBERT模型...")
            from api import annotate_text
            self.annotate_text = annotate_text
            self.model_loaded = True
            print("模型加载成功！")
        except Exception as e:
            print(f"模型加载失败: {e}")
            self.model_loaded = False
    
    def create_widgets(self):
        """创建界面组件"""
        # 主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 配置网格权重
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)
        
        # 标题
        title_label = ttk.Label(main_frame, text="PhenoBERT 表型识别工具", font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        # 模型状态
        status_text = "模型状态: " + ("已加载" if self.model_loaded else "加载失败")
        status_label = ttk.Label(main_frame, text=status_text, 
                               foreground="green" if self.model_loaded else "red")
        status_label.grid(row=1, column=0, columnspan=2, pady=(0, 10))
        
        # 输入文本标签
        input_label = ttk.Label(main_frame, text="输入文本:")
        input_label.grid(row=2, column=0, sticky=tk.W, pady=(0, 5))
        
        # 输入文本框
        self.input_text = scrolledtext.ScrolledText(main_frame, height=10, width=80)
        self.input_text.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        
        # 按钮框架
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=4, column=0, columnspan=2, pady=(0, 10))
        
        # 预测按钮
        predict_button = ttk.Button(button_frame, text="开始预测", command=self.predict)
        predict_button.pack(side=tk.LEFT, padx=(0, 10))
        
        # 清空按钮
        clear_button = ttk.Button(button_frame, text="清空", command=self.clear_text)
        clear_button.pack(side=tk.LEFT, padx=(0, 10))
        
        # 加载文件按钮
        load_file_button = ttk.Button(button_frame, text="加载文件", command=self.load_file)
        load_file_button.pack(side=tk.LEFT, padx=(0, 10))
        
        # 保存结果按钮
        save_button = ttk.Button(button_frame, text="保存结果", command=self.save_result)
        save_button.pack(side=tk.LEFT)
        
        # 结果标签
        result_label = ttk.Label(main_frame, text="预测结果:")
        result_label.grid(row=5, column=0, sticky=tk.W, pady=(10, 5))
        
        # 结果文本框
        self.result_text = scrolledtext.ScrolledText(main_frame, height=15, width=80)
        self.result_text.grid(row=6, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 示例文本
        example_text = """示例文本:
Patient shows signs of short stature and severe headache. 
The patient has facial dysmorphism and hearing loss."""
        
        self.input_text.insert(tk.END, example_text)
    
    def predict(self):
        """执行预测"""
        if not self.model_loaded:
            messagebox.showerror("错误", "模型未加载，无法进行预测")
            return
        
        # 获取输入文本
        text = self.input_text.get(1.0, tk.END).strip()
        
        if not text:
            messagebox.showwarning("警告", "请输入文本")
            return
        
        try:
            # 清空结果
            self.result_text.delete(1.0, tk.END)
            
            # 显示处理中
            self.result_text.insert(tk.END, "正在处理...\n")
            self.root.update()
            
            # 执行预测
            result = self.annotate_text(text)
            
            # 显示结果
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, f"输入文本:\n{text}\n\n")
            self.result_text.insert(tk.END, f"预测结果:\n{result}\n")
            
        except Exception as e:
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, f"预测失败: {str(e)}")
            messagebox.showerror("错误", f"预测失败: {str(e)}")
    
    def clear_text(self):
        """清空文本"""
        self.input_text.delete(1.0, tk.END)
        self.result_text.delete(1.0, tk.END)
    
    def load_file(self):
        """加载文件"""
        file_path = filedialog.askopenfilename(
            title="选择文本文件",
            filetypes=[("文本文件", "*.txt"), ("所有文件", "*.*")]
        )
        
        if file_path:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                self.input_text.delete(1.0, tk.END)
                self.input_text.insert(tk.END, content)
                
            except Exception as e:
                messagebox.showerror("错误", f"加载文件失败: {str(e)}")
    
    def save_result(self):
        """保存结果"""
        result = self.result_text.get(1.0, tk.END).strip()
        
        if not result:
            messagebox.showwarning("警告", "没有结果可保存")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="保存结果",
            defaultextension=".txt",
            filetypes=[("文本文件", "*.txt"), ("所有文件", "*.*")]
        )
        
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(result)
                
                messagebox.showinfo("成功", f"结果已保存到: {file_path}")
                
            except Exception as e:
                messagebox.showerror("错误", f"保存失败: {str(e)}")

def main():
    """主函数"""
    print("启动PhenoBERT GUI...")
    
    try:
        root = tk.Tk()
        app = PhenoBERTGUI(root)
        root.mainloop()
    except Exception as e:
        print(f"GUI启动失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 