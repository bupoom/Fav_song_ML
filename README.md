# Fav_song_ML
seperate song that i like and i don't ML

FAVORITE SONG TESTER
ที่มาและความสำคัญ
ในทุกวันนั้นผมต้องการจะหาเพลงใหม่ๆอยู่เสมอ แต่เนื่องด้วยเวลาที่ไม่เพียงพอและความเหนื่อยล้าจากการเรียน ทำให้ไม่มีเวลามากพอจะเข้าไปฟังเพลงใดๆใน youtube music , spotify หรือ platform อื่นๆ
ดังนั้นผมจึงอยากที่จะทำ model ML ที่ช่วยหาเพลงที่ใช่ จากลักษณะเพลงที่ผมได้ทำเป็น DATASET และนำไปให้มัน Train (แต่ไม่ได้นำขึ้น GIT HUB เนื่องจากไม่แน่ใจเรื่องลิขสิทธิ์) ทำให้ MODEL นี้น่าจะเป็นประโยชน์อย่างมากกับผู้ที่อยากจะหาเพลงใหม่ๆแต่ไม่มีเวลามากพอที่จะมานั่งฟังทุกเพลง
 	ซึ่งเหตุผลที่ต้องใช้ CNN ที่ใช้ MFCC นั้นเนื่องจาก เพลงเป็นข้อมูลหลากมิติที่ไม่ตายตัวและแยกประเภทได้ยาก ไม่สามารถนำ model เช่น logistic Regression หรือ binary Classification มาจำแนกประเภทว่าชอบหรือจะไม่ชอบได้

รูปแบบและคำอธิบาย Model
Model ที่ออกแบบนั้นนำไปมีฐานคือ technique การ Transform Signal แบบนึงที่เรียกว่า MFCC (Mel-frequency cepstral coefficients) ดยจะเก็บคุณลักษณะของเสียงจาก File โประเภท Wav แล้วแปลงเสียงให้อยู่ในรูปของแกนเวลาและความถี่โดยไม่เหมือนกับ Wavelet เนื่องจากใช้  Mel scale ในการเพิ่มความสำคัญที่ความถี่ต่าง ซึ่งคล้ายกับได้ยินของมนุษย์โดยเน้นย่านความถี่ต่ำมากกว่า ซึ่งโดยทั่วไปใช้ในงานการรู้จำเสียงพูดอัตโนมัติอยู่แล้ว


(ภาพที่ได้จากเพลงมที่อยู่ใน dataset ซึ่งทำ MFCC ด้วย Library librosa)


จากการทำ MFCC ก็นำเข้าไปใน Convolution function เพื่อ Extract Feature ที่สำคัญ เข้า Batch Normalization ทำให้ model เสถียรไม่ Overfit จนเกินไปและใช้ ReLu เพื่อสร้างความ Non-linearity ทำซ้ำอีก 2 ครั้ง และนำเข้า adaptive Averagepool2d เพื่อลดการประมวลผลในชั้นถัดไปหรือ Fully connected layer  และทำ softmax เพื่อทำให้ output เป็นคำตอบความน่าจะเป็นของทั้งสองคลาสว่าชอบหรือไม่
 
อธิบายส่วนของโค้ด  https://github.com/bupoom/Fav_song_ML
Download Dataset and Clean dataset 
ส่วนแรกคือ ML_DownloadAndCleaning.py  คือส่วนที่ใช้ Library เช่น yt_dlp, Librosa 
,soundfile ในการ Dowload File จาก URL csv ที่ชื่อ testset_url.csv และ urls_input.csv ตัวอย่างเช่น
	
URL
Class
https://www.youtube.com/watch?v=dQw4w9WgXcQ
like
https://www.youtube.com/watch?v=StyPweNWff8
dislike


ซึ่งจะทำการดึง URL จากไฟล์ CSV และนำไปทำเป็นเป็น wav ไฟล์และทำการ Dowsampling ด้วยการลด Sample Rate เพื่อลดการคำนวนลง เนื่องจากเป็น Project ระยะเวลาสั้นทำให้ขนาด Sample size เหลือเพียง 24000  (ยิ่ง ขนาด Sampling Rate สูง model ยิ่งหา Feature สำคัญได้เยอะขึ้น) และตัดให้เหลือ Duration เพียงเพื่อไม่ให้ Model สนใจส่วนที่ไม่จำเป็นเช่น introduction หรือช่วงที่เป็น ช่วง Airtime
Modeling and Training model
ML_Modelingandtraining.py ทำหน้าที่สร้าง Dataset เพื่อให้สะดวกต่อการเรียกใช้สร้างClass model CNN และ Train models ตาม Archetecture ที่ได้กล่าวไปข้างต้นซึ่งมี การตั้ง
ค่าการ Train ดังนี้  
Loss Function => CrossEntropyLoss() ของ Torch.nn ซึ่งเหมาะมากๆกับงาน CNN ที่เป็น 2D 
Optimizer => optim.Adam() ซึ่งทำให้ model เรียนรู้เร็วและเสถียร
Learning Rate => 0.001 ซึ่งไม่ช้าไปและเร็วไปสำหรับ optim.Adam
	และ save Model เพื่อนำไป Testing

Model Testing
ML_testing.py test Model จะโหลดไฟล์เสียง .wav ในโฟลเดอร์ audio_test_data แล้วแปลงเป็น MFCC ด้วย librosa (ลด sample rate เหลือ 24 kHz และจำกัดเวลา 20 วินาที) เพื่อสกัดคุณลักษณะสำคัญของเสียงดนตรี ข้อมูล MFCC ถูกปรับรูปให้เข้ากับอินพุตของ CNN ก่อนส่งเข้าทำนาย ผลลัพธ์ที่ได้ถูกเทียบกับคลาสจริงเพื่อคำนวณ accuracy พร้อมบันทึกผลทั้งหมดลงใน DataFrame โดยระบุชื่อไฟล์ คลาสจริง คลาสที่ทำนาย และสถานะ (Correct/Incorrect/Error) สุดท้ายสรุปสถิติความแม่นยำของโมเดลเพื่อประเมินประสิทธิภาพในการจำแนกเสียงเพลง. 
DATASET
Dataset ผมได้ทำขึ้มาเองจากเพลงที่ผมชอบ 40 และใช้สุ่ม เพลงอื่นๆที่ไม่ได้ชอบมาอีก 100 เพลงซึ่งทั้งหมดอยู่ในไฟล์ CSV ที่ชื่อว่า urls_input.csv และ testset_url.csv ซึ่งมีข้อมูล  testset อยู่ ทั้งหมด 15 เพลง
EVALUATE
	ตัวโค้ดจะอยู่ใน File analyst.py (github) ซึ่งจะแสดงผลกราฟ Loss ระหว่างการเทรน และ แสดง Metric (Accuracy, Precision, Recall) หลังการทดสอบโดยจะรวมไว้ในโค้ดเดียวกัน


กราฟ Loss ที่เห็นนั้นมีคือการที่ model ได้รับการ Train 15 Epoch ซึ่งจะเห็นได้ว่าที่ Loss ลดลง ยกเว้น Epoch และ ที่ 2 และ 12 เกิดจากการที่ใช้ Batch Randomness ในการกระจายตัว Weight Model

Accuracy : 0.5714 		Precision: 0.6250		Recall   : 0.6250
Accuracy มีค่าที่ต่ำ แสดงว่าโมเดลยังทำนายผิดพลาดค่อนข้างมาก ซึ่งอาจเกิดจากหลายสาเหตุ เช่น ขนาดของ Dataset ที่ใช้ในการฝึกมีน้อยเกินไป ทำให้โมเดลเรียนรู้ pattern ได้ไม่ครอบคลุม หรือโครงสร้างของโมเดล (Model Architecture) ยังไม่ซับซ้อนเพียงพอในการจับลักษณะเฉพาะของข้อมูลเสียงได้ดี อย่างไรก็ตาม ค่า Precision และ Recall ที่สูงกว่า Accuracy เล็กน้อย แสดงให้เห็นว่าโมเดลยังสามารถจำแนกคลาสบวก (Positive Class) ได้พอสมควร กล่าวคือ มีแนวโน้มที่จะทำนายคลาสเป้าหมายได้แม่นยำในบางกรณี แม้โดยรวมยังต้องปรับปรุงประสิทธิภาพเพิ่มเติม เช่น การเพิ่มจำนวนข้อมูลฝึก การปรับพารามิเตอร์ (Hyperparameter Tuning) หรือปรับโครงสร้างโมเดลให้เหมาะสมยิ่งขึ้น

อ้างอิง
	บทความการใช้งาน MFCC และ Performance ที่ได้ : Logan, B. (2000). Mel Frequency Cepstral Coefficients for music modeling. Proceedings of the International Symposium on Music Information Retrieval (ISMIR), 1–11.