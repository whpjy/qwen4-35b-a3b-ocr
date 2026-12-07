import { commercialFieldValue, type CommercialSection } from './commercialResult';
import type { FieldView } from './resultAdapter';
import s from './commercialInsurance.module.css';

export function CommercialFields({ sections, search }: {
  sections: CommercialSection[]; search: string;
}) {
  const fields = sections.flatMap(section => section.groups.flatMap(group => group.fields.map(f => ({ ...f,
    id: `${section.id}/${group.id}/${f.id}`,
    label: section.id === 'items' ? `${group.label} · ${f.label}` : f.label,
  })))).filter(f => !search || `${f.label} ${commercialFieldValue(f)} ${f.components.map(c => `${c.label} ${commercialFieldValue(c)}`).join(' ')}`.toLowerCase().includes(search.toLowerCase()));
  const renderField = (f: FieldView) => <div className={s.field} key={f.id}>
    <div className={s.fieldLabel}>{f.label}</div>
    <div className={s.fieldValue}>{commercialFieldValue(f)}</div>
    {!!f.components.length && <div className={s.components}>{f.components.map(renderField)}</div>}
  </div>;
  return <>{fields.map(renderField)}{!fields.length && <div className={s.emptyResult}>{search ? '没有找到匹配的字段' : '未返回字段，请核对原保单。'}</div>}</>;
}

