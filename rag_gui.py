"""
RAG问答系统GUI版本
功能：
1. 弹出窗口要求用户输入DeepSeek API密钥并保存
2. 选择文本文件进行向量化
3. 在聊天界面输入问题并获取回答
"""
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from pathlib import Path
from typing import Optional
import threading
from file_translator import trans_file

from test_main import RAGQASystem, load_api_key


class APIKeyDialog:
    """API密钥输入对话框"""
    
    def __init__(self, parent, existing_key: str = ""):
        """
        初始化API密钥对话框
        
        Args:
            parent: 父窗口
            existing_key: 已存在的API密钥
        """
        self.result = None
        
        # 创建对话框窗口
        self.dialog = tk.Toplevel(parent)
        self.dialog.title("输入DeepSeek API密钥")
        self.dialog.geometry("500x200")
        self.dialog.resizable(False, False)
        self.dialog.transient(parent)
        self.dialog.grab_set()
        
        # 居中显示
        self.dialog.update_idletasks()
        x = (self.dialog.winfo_screenwidth() // 2) - (self.dialog.winfo_width() // 2)
        y = (self.dialog.winfo_screenheight() // 2) - (self.dialog.winfo_height() // 2)
        self.dialog.geometry(f"+{x}+{y}")
        
        # 创建界面元素
        frame = ttk.Frame(self.dialog, padding="20")
        frame.pack(fill=tk.BOTH, expand=True)
        
        # 标签
        label = ttk.Label(
            frame,
            text="请输入您的DeepSeek API密钥:",
            font=("Arial", 10)
        )
        label.pack(anchor=tk.W, pady=(0, 10))
        
        # 输入框
        self.entry = ttk.Entry(frame, width=50, show="*", font=("Arial", 10))
        self.entry.pack(fill=tk.X, pady=(0, 20))
        if existing_key:
            self.entry.insert(0, existing_key)
        self.entry.focus()
        
        # 按钮框架
        button_frame = ttk.Frame(frame)
        button_frame.pack(fill=tk.X)
        
        # 保存按钮
        save_btn = ttk.Button(
            button_frame,
            text="保存",
            command=self.save_key
        )
        save_btn.pack(side=tk.RIGHT, padx=(10, 0))
        
        # 取消按钮
        cancel_btn = ttk.Button(
            button_frame,
            text="取消",
            command=self.cancel
        )
        cancel_btn.pack(side=tk.RIGHT)
        
        # 绑定回车键
        self.entry.bind("<Return>", lambda e: self.save_key())
        self.dialog.bind("<Escape>", lambda e: self.cancel())
    
    def save_key(self):
        """保存API密钥"""
        api_key = self.entry.get().strip()
        if not api_key:
            messagebox.showwarning("警告", "API密钥不能为空！")
            return
        
        self.result = api_key
        self.dialog.destroy()
    
    def cancel(self):
        """取消操作"""
        self.dialog.destroy()


class RAGGUI:
    """RAG问答系统GUI主窗口"""
    
    def __init__(self):
        """初始化GUI应用"""
        self.root = tk.Tk()
        self.root.title("RAG问答系统")
        self.root.geometry("900x700")
        self.root.minsize(800, 600)
        
        # 系统变量
        self.qa_system: Optional[RAGQASystem] = None
        self.api_key_file = "test_apikey_deepseek.txt"
        
        # 创建界面
        self.create_widgets()
        
        # 检查并加载API密钥
        self.check_api_key()
    
    def create_widgets(self):
        """创建界面组件"""
        # 主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 顶部工具栏
        toolbar = ttk.Frame(main_frame)
        toolbar.pack(fill=tk.X, pady=(0, 10))
        
        # API密钥按钮
        self.api_key_btn = ttk.Button(
            toolbar,
            text="设置API密钥",
            command=self.set_api_key
        )
        self.api_key_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        # 加载文件按钮
        self.load_file_btn = ttk.Button(
            toolbar,
            text="加载文本文件",
            command=self.load_file,
            state=tk.DISABLED
        )
        self.load_file_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        # 状态标签
        self.status_label = ttk.Label(
            toolbar,
            text="状态: 未初始化",
            foreground="gray"
        )
        self.status_label.pack(side=tk.LEFT, padx=(20, 0))
        
        # 分隔线
        separator = ttk.Separator(main_frame, orient=tk.HORIZONTAL)
        separator.pack(fill=tk.X, pady=(0, 10))
        
        # 聊天区域
        chat_frame = ttk.Frame(main_frame)
        chat_frame.pack(fill=tk.BOTH, expand=True)
        
        # 聊天显示区域
        chat_label = ttk.Label(chat_frame, text="对话记录:", font=("Arial", 10, "bold"))
        chat_label.pack(anchor=tk.W, pady=(0, 5))
        
        self.chat_display = scrolledtext.ScrolledText(
            chat_frame,
            wrap=tk.WORD,
            font=("Arial", 10),
            state=tk.DISABLED,
            bg="#f5f5f5"
        )
        self.chat_display.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # 输入区域
        input_frame = ttk.Frame(chat_frame)
        input_frame.pack(fill=tk.X)
        
        input_label = ttk.Label(input_frame, text="输入问题:", font=("Arial", 10, "bold"))
        input_label.pack(anchor=tk.W, pady=(0, 5))
        
        # 输入框和按钮框架
        input_btn_frame = ttk.Frame(input_frame)
        input_btn_frame.pack(fill=tk.X)
        
        self.question_entry = tk.Text(
            input_btn_frame,
            height=3,
            wrap=tk.WORD,
            font=("Arial", 10)
        )
        self.question_entry.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        self.question_entry.bind("<Control-Return>", lambda e: self.ask_question())
        
        # 发送按钮
        self.send_btn = ttk.Button(
            input_btn_frame,
            text="发送\n(Ctrl+Enter)",
            command=self.ask_question,
            state=tk.DISABLED,
            width=12
        )
        self.send_btn.pack(side=tk.RIGHT)
        
        # 进度条（初始隐藏）
        self.progress = ttk.Progressbar(
            main_frame,
            mode='indeterminate',
            length=300
        )
        self.progress.pack_forget()
    
    def check_api_key(self):
        """检查并加载API密钥"""
        api_key = load_api_key(self.api_key_file)
        if api_key:
            # 有API密钥，初始化系统
            self.init_system(api_key)
        else:
            # 没有API密钥，弹出输入对话框
            self.set_api_key()
    
    def set_api_key(self):
        """设置API密钥"""
        # 获取现有密钥
        existing_key = load_api_key(self.api_key_file)
        
        # 弹出输入对话框
        dialog = APIKeyDialog(self.root, existing_key)
        self.root.wait_window(dialog.dialog)
        
        if dialog.result:
            # 保存API密钥
            try:
                with open(self.api_key_file, 'w', encoding='utf-8') as f:
                    f.write(dialog.result)
                messagebox.showinfo("成功", "API密钥已保存！")
                # 初始化系统
                self.init_system(dialog.result)
            except Exception as e:
                messagebox.showerror("错误", f"保存API密钥失败: {e}")
    
    def init_system(self, api_key: str):
        """初始化RAG问答系统"""
        try:
            self.status_label.config(text="状态: 正在初始化...", foreground="orange")
            self.root.update()
            
            # 在新线程中初始化（避免界面卡顿）
            def init_thread():
                try:
                    self.qa_system = RAGQASystem(api_key=api_key)
                    self.root.after(0, self.on_system_ready)
                except Exception as e:
                    self.root.after(0, lambda: self.on_init_error(str(e)))
            
            threading.Thread(target=init_thread, daemon=True).start()
        
        except Exception as e:
            messagebox.showerror("错误", f"初始化系统失败: {e}")
            self.status_label.config(text="状态: 初始化失败", foreground="red")
    
    def on_system_ready(self):
        """系统初始化完成"""
        self.status_label.config(text="状态: 就绪", foreground="green")
        self.load_file_btn.config(state=tk.NORMAL)
        self.add_message("系统", "系统初始化完成！请加载文本文件进行向量化。", "system")
    
    def on_init_error(self, error_msg: str):
        """系统初始化失败"""
        self.status_label.config(text="状态: 初始化失败", foreground="red")
        messagebox.showerror("错误", f"系统初始化失败: {error_msg}")
    
    def load_file(self):
        """加载并向量化文本文件"""
        # 选择文件
        file_path = filedialog.askopenfilename(
            title="选择文件",
            filetypes=[
                ("所有支持文件", "*.txt;*.pdf;*.docx"),
                ("文本文件", "*.txt"),
                ("PDF文件", "*.pdf"),
                ("Word文件", "*.docx"),
                ("所有文件", "*.*")
            ]
        )
        
        if not file_path:
            return
        
        # 禁用按钮
        self.load_file_btn.config(state=tk.DISABLED)
        self.send_btn.config(state=tk.DISABLED)
        
        # 根据文件类型更新状态消息
        file_suffix = Path(file_path).suffix.lower()
        if file_suffix in ['.pdf', '.docx']:
            self.status_label.config(text="状态: 正在转换并向量化...", foreground="orange")
        else:
            self.status_label.config(text="状态: 正在向量化...", foreground="orange")
        
        # 显示进度条
        self.progress.pack(pady=10)
        self.progress.start()
        
        # 在新线程中处理文件
        def process_thread():
            try:
                # 检查是否需要转换
                current_file_path = file_path
                file_suffix = Path(current_file_path).suffix.lower()
                
                if file_suffix in ['.pdf', '.docx']:
                    # 生成输出路径 (原文件名.txt)
                    output_path = str(Path(current_file_path).with_suffix('.txt'))
                    # 转换文件
                    trans_file(current_file_path, output_path)
                    current_file_path = output_path
                
                num_chunks = self.qa_system.vectorize_file(current_file_path, clear_existing=False)
                self.root.after(0, lambda: self.on_file_processed(current_file_path, num_chunks))
            except Exception as e:
                self.root.after(0, lambda: self.on_file_error(str(e)))
        
        threading.Thread(target=process_thread, daemon=True).start()
    
    def on_file_processed(self, file_path: str, num_chunks: int):
        """文件处理完成"""
        self.progress.stop()
        self.progress.pack_forget()
        self.load_file_btn.config(state=tk.NORMAL)
        self.send_btn.config(state=tk.NORMAL)
        self.status_label.config(text="状态: 就绪", foreground="green")
        
        filename = Path(file_path).name
        self.add_message(
            "系统",
            f"文件 '{filename}' 向量化完成！共生成 {num_chunks} 个文本块。\n现在可以开始提问了。",
            "system"
        )
    
    def on_file_error(self, error_msg: str):
        """文件处理失败"""
        self.progress.stop()
        self.progress.pack_forget()
        self.load_file_btn.config(state=tk.NORMAL)
        self.status_label.config(text="状态: 错误", foreground="red")
        messagebox.showerror("错误", f"文件处理失败: {error_msg}")
    
    def ask_question(self):
        """提问并获取回答"""
        question = self.question_entry.get("1.0", tk.END).strip()
        if not question:
            messagebox.showwarning("警告", "请输入问题！")
            return
        
        # 检查系统是否就绪
        if not self.qa_system:
            messagebox.showwarning("警告", "系统未初始化！")
            return
        
        # 检查是否有向量化的数据
        info = self.qa_system.get_info()
        if info["document_count"] == 0:
            messagebox.showwarning("警告", "请先加载并向量化文本文件！")
            return
        
        # 显示用户问题
        self.add_message("您", question, "user")
        
        # 清空输入框
        self.question_entry.delete("1.0", tk.END)
        
        # 禁用输入
        self.question_entry.config(state=tk.DISABLED)
        self.send_btn.config(state=tk.DISABLED)
        self.status_label.config(text="状态: 正在思考...", foreground="orange")
        
        # 在新线程中处理问题
        def ask_thread():
            try:
                answer = self.qa_system.ask_question(question)
                self.root.after(0, lambda: self.on_answer_received(answer))
            except Exception as e:
                self.root.after(0, lambda: self.on_answer_error(str(e)))
        
        threading.Thread(target=ask_thread, daemon=True).start()
    
    def on_answer_received(self, answer: str):
        """收到回答"""
        self.add_message("助手", answer, "assistant")
        self.question_entry.config(state=tk.NORMAL)
        self.send_btn.config(state=tk.NORMAL)
        self.status_label.config(text="状态: 就绪", foreground="green")
        self.question_entry.focus()
    
    def on_answer_error(self, error_msg: str):
        """回答失败"""
        self.add_message("系统", f"错误: {error_msg}", "error")
        self.question_entry.config(state=tk.NORMAL)
        self.send_btn.config(state=tk.NORMAL)
        self.status_label.config(text="状态: 错误", foreground="red")
        self.question_entry.focus()
    
    def add_message(self, sender: str, message: str, msg_type: str = "user"):
        """添加消息到聊天显示区域"""
        self.chat_display.config(state=tk.NORMAL)
        
        # 根据消息类型设置颜色
        if msg_type == "user":
            tag = "user"
            color = "#0066cc"
        elif msg_type == "assistant":
            tag = "assistant"
            color = "#009900"
        elif msg_type == "system":
            tag = "system"
            color = "#666666"
        else:  # error
            tag = "error"
            color = "#cc0000"
        
        # 配置标签样式
        self.chat_display.tag_config(tag, foreground=color, font=("Arial", 10, "bold"))
        self.chat_display.tag_config("normal", foreground="#000000", font=("Arial", 10))
        
        # 添加消息
        self.chat_display.insert(tk.END, f"{sender}: ", tag)
        self.chat_display.insert(tk.END, f"{message}\n\n", "normal")
        
        # 滚动到底部
        self.chat_display.see(tk.END)
        self.chat_display.config(state=tk.DISABLED)
    
    def run(self):
        """运行GUI应用"""
        self.root.mainloop()


def main():
    """主函数"""
    app = RAGGUI()
    app.run()


if __name__ == "__main__":
    main()
