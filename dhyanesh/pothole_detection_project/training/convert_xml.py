import xml.etree.ElementTree as ET
import os

def convert_box(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    return (x * dw, y * dh, w * dw, h * dh)

def convert_xml_to_yolo(xml_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for xml_file in os.listdir(xml_dir):
        if not xml_file.endswith('.xml'):
            continue
            
        tree = ET.parse(os.path.join(xml_dir, xml_file))
        root = tree.getroot()
        size = root.find('size')
        w = int(size.find('width').text)
        h = int(size.find('height').text)

        with open(os.path.join(output_dir, xml_file.replace('.xml', '.txt')), 'w') as f:
            for obj in root.iter('object'):
                # Assuming the class name in XML is 'pothole'
                cls = obj.find('name').text
                if cls != 'pothole':
                    continue
                
                xmlbox = obj.find('bndbox')
                b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text), 
                     float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))
                bb = convert_box((w, h), b)
                # Class index 0 for pothole
                f.write(f"0 {' '.join([f'{a:.6f}' for a in bb])}\n")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python convert_xml.py <input_xml_dir> <output_txt_dir>")
    else:
        convert_xml_to_yolo(sys.argv[1], sys.argv[2])
